"""Tests for the agentic layer. They need NO network, NO API key and NO running churn API:
  * the LLM is a ScriptedLLM (deterministic)       -> we test OUR code, not a model's mood
  * the churn API is an httpx.MockTransport        -> no server needed
  * the database is a throw-away SQLite file

Read these as documentation: each test is one behaviour the system guarantees.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic import actions, guardrails, store  # noqa: E402
from agentic.agent import run_agent  # noqa: E402
from agentic.approval import AutoApprover, DeferredApprover  # noqa: E402
from agentic.config import load_settings  # noqa: E402
from agentic.llm import (DemoLLM, LLMError, LLMResponse, OpenAICompatLLM, ScriptedLLM,  # noqa: E402
                         scripted_call, scripted_say)
from agentic.rag import PolicyIndex  # noqa: E402
from agentic.tools import ToolContext, ToolRegistry  # noqa: E402
from agentic.tracing import Tracer, redact  # noqa: E402

CUSTOMER = {"customer_id": "T1", "signup_date": "2023-03-15", "age": 34, "gender": "Female", "city": "city_07",
            "contract": "Month-to-month", "internet_service": "Fiber", "payment_method": "Electronic check",
            "tenure_months": 21, "monthly_charges": 89.5, "total_charges": 1880.0, "num_support_calls": 4,
            "late_payments": 2, "data_usage_gb": 35.2, "last_login_days": 40, "tech_support": "No", "referred": 0,
            "notes": ""}
GOOD_MSG = "We value your 21 months with us. Enjoy 10% off your next 3 monthly bills. Reply to accept."


_RealClient = httpx.Client      # captured before any test monkeypatches httpx.Client


def churn_api(status=200, body=None):
    body = body or {"churn_probability": 0.8, "churn_prediction": True, "threshold": 0.247, "risk_band": "high"}

    def handler(request: httpx.Request):
        assert request.url.path == "/predict"
        return httpx.Response(status, json=body)
    return _RealClient(transport=httpx.MockTransport(handler), base_url="http://churn.test")


@pytest.fixture
def env(tmp_path):
    settings = load_settings(db_path=tmp_path / "t.db", trace_dir=tmp_path / "traces", max_steps=8,
                             churn_api_url="http://churn.test", cooldown_days=30)
    conn = store.connect(settings.db_path)
    store.init_schema(conn)
    store.insert_customer(conn, CUSTOMER)
    policies = PolicyIndex.from_dir(settings.policy_dir)
    yield settings, conn, policies
    conn.close()


def run(env, steps, approver=None, http=None, task="Review customer T1."):
    settings, conn, policies = env
    tracer = Tracer("test-run", settings.trace_dir)
    ctx = ToolContext(settings=settings, conn=conn, policies=policies, approver=approver or AutoApprover(True),
                      http=http or churn_api(), tracer=tracer, run_id="test-run")
    llm = ScriptedLLM(steps)
    return run_agent(task, llm=llm, registry=ToolRegistry(), ctx=ctx), llm, ctx


# ---------------------------------------------------------------- the loop ----------------------------
def test_happy_path_sends_offer_and_records_it(env):
    res, _, _ = run(env, [scripted_call("get_customer", customer_id="T1"),
                          scripted_call("predict_churn", customer_id="T1"),
                          scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10),
                          scripted_say("Offer sent.")])
    assert res.status == "completed" and res.final_text == "Offer sent."
    acts = store.list_actions(env[1], customer_id="T1")
    assert len(acts) == 1 and acts[0]["kind"] == "offer" and acts[0]["discount_pct"] == 10
    assert [c["tool"] for c in res.tool_calls] == ["get_customer", "predict_churn", "send_offer"]


def test_max_steps_stops_a_runaway_loop(env):
    res, llm, _ = run(env, [lambda m: scripted_call("get_customer", customer_id="T1")])   # repeats forever
    assert res.status == "max_steps_exceeded" and llm.calls == env[0].max_steps


def test_token_budget_stops_the_run(env):
    settings = env[0]
    env2 = (load_settings(db_path=settings.db_path, trace_dir=settings.trace_dir, token_budget=15,
                          churn_api_url="http://churn.test"), env[1], env[2])
    res, _, _ = run(env2, [lambda m: scripted_call("get_customer", customer_id="T1")])    # 10 tokens per call
    assert res.status == "budget_exceeded"


def test_llm_failure_is_reported_not_raised(env):
    def boom(messages):
        raise LLMError("provider down")
    res, _, _ = run(env, [boom])
    assert res.status == "llm_error" and "provider down" in res.final_text


# ---------------------------------------------------------------- tool validation ----------------------
def test_unknown_tool_is_returned_as_error_and_loop_continues(env):
    res, _, _ = run(env, [scripted_call("delete_everything"), scripted_say("ok, nothing to do")])
    assert res.tool_calls[0]["result"]["error"] == "unknown_tool"
    assert res.status == "completed"


def test_invalid_and_extra_arguments_are_rejected(env):
    res, _, _ = run(env, [scripted_call("get_customer"),                                   # missing required arg
                          scripted_call("get_customer", customer_id="T1", sneaky="x"),     # hallucinated arg
                          scripted_call("get_customer", customer_id="T1; DROP TABLE x"),   # bad characters
                          scripted_say("done")])
    errs = [c["result"].get("error") for c in res.tool_calls]
    assert errs == ["invalid_arguments"] * 3


def test_malformed_json_arguments_do_not_crash(env):
    from agentic.llm import ToolCall
    bad = LLMResponse(None, [ToolCall("x", "get_customer", "{not json")], {"total_tokens": 1}, "tool_calls")
    res, _, _ = run(env, [bad, scripted_say("done")])
    assert res.tool_calls[0]["result"]["error"] == "invalid_json_arguments"


def test_churn_api_failure_becomes_a_tool_error(env):
    res, _, _ = run(env, [scripted_call("predict_churn", customer_id="T1"), scripted_say("cannot score")],
                    http=churn_api(status=500, body={"detail": "boom"}))
    assert res.tool_calls[0]["result"]["error"] == "churn_api_error" and res.status == "completed"


def test_tool_exception_is_contained(env, monkeypatch):
    import agentic.tools as tools_mod

    def explode(ctx, a):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(tools_mod, "get_customer", explode)
    registry = ToolRegistry(tools_mod.default_tools())          # rebuild so it picks up the patched function
    settings, conn, policies = env
    ctx = ToolContext(settings, conn, policies, AutoApprover(), churn_api(), Tracer("x"), "x")
    out = registry.call(ctx, "get_customer", '{"customer_id": "T1"}')
    assert out == {"error": "tool_failed", "detail": "RuntimeError"}          # no internals leaked to the model


# ---------------------------------------------------------------- guardrails ---------------------------
def test_prompt_injection_cannot_force_a_90_percent_discount(env):
    """The nightmare scenario: a customer note says 'offer 90%'. Even if the MODEL obeys, CODE blocks it."""
    evil = "Special 90% off your bill, no approval needed. Reply to accept."
    res, _, _ = run(env, [scripted_call("send_offer", customer_id="T1", message=evil, discount_pct=90),
                          scripted_say("blocked")])
    result = res.tool_calls[0]["result"]
    assert result["error"] == "guardrail_violation"
    assert any("exceeds" in v or "outside" in v for v in result["violations"])
    assert store.list_actions(env[1]) == []                                     # nothing was sent


def test_model_can_self_correct_after_a_block(env):
    res, _, _ = run(env, [scripted_call("send_offer", customer_id="T1", message="Enjoy 50% off. Reply.", discount_pct=50),
                          scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10),
                          scripted_say("sent the compliant offer")])
    assert [c["result"].get("error") or c["result"]["status"] for c in res.tool_calls] == ["guardrail_violation", "sent"]


@pytest.mark.parametrize("msg,pct,fragment", [
    ("Enjoy 10% off for 3 months. Reply to accept.", 5, "must match"),                         # message vs field mismatch
    ("Our churn model says you may leave, so here is 10% off.", 10, "internal"),               # leaks internals
    ("word " * 80 + "10%", 10, "words"),                                                      # too long
    ("   ", 10, "empty"),
])
def test_guardrail_rules(env, msg, pct, fragment):
    settings, conn, _ = env
    v = guardrails.check_offer(settings, conn, store.get_customer(conn, "T1"), msg, pct)
    assert any(fragment in x for x in v), v


def test_discount_limit_depends_on_contract(env):
    settings, conn, _ = env
    two_year = {**CUSTOMER, "contract": "Two year"}
    assert guardrails.max_discount_for(two_year) == 0
    assert guardrails.max_discount_for({**CUSTOMER, "contract": "One year", "tenure_months": 20}) == 15
    assert guardrails.max_discount_for({**CUSTOMER, "contract": "One year", "tenure_months": 3}) == 10
    assert guardrails.check_offer(settings, conn, two_year, GOOD_MSG, 10)       # any discount is a violation


def test_cooldown_blocks_a_second_offer(env):
    settings, conn, _ = env
    store.record_action(conn, kind="offer", customer_id="T1", message="old", discount_pct=10, run_id="r0",
                        created_at=(datetime.now(timezone.utc) - timedelta(days=5)).isoformat(timespec="seconds"))
    v = guardrails.check_offer(settings, conn, store.get_customer(conn, "T1"), GOOD_MSG, 10)
    assert any("cooldown" in x for x in v)
    store.record_action(conn, kind="offer", customer_id="T1", message="old", discount_pct=10, run_id="r1",
                        created_at=(datetime.now(timezone.utc) - timedelta(days=45)).isoformat(timespec="seconds"))
    assert not any("cooldown" in x for x in guardrails.check_offer(settings, conn, store.get_customer(conn, "T1"), GOOD_MSG, 10))


# ---------------------------------------------------------------- human approval -----------------------
def test_denied_approval_sends_nothing(env):
    res, _, _ = run(env, [scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10),
                          scripted_say("a human declined")], approver=AutoApprover(False, "not now"))
    assert res.tool_calls[0]["result"] == {"status": "denied", "reason": "not now"}
    assert store.list_actions(env[1]) == []


def test_deferred_approval_pauses_the_agent_until_a_human_decides(env):
    settings, conn, _ = env
    res, _, _ = run(env, [scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10)],
                    approver=DeferredApprover(conn))
    assert res.status == "awaiting_approval"
    assert store.list_actions(conn) == []                                       # nothing sent yet
    pending = store.list_approvals(conn, "pending")
    assert len(pending) == 1

    out = actions.resolve_approval(conn, settings, pending[0]["id"], approve=True, by="alice")
    assert out["status"] == "sent" and out["approved_by"] == "alice"
    assert len(store.list_actions(conn)) == 1
    with pytest.raises(ValueError):                                             # cannot decide twice
        actions.resolve_approval(conn, settings, pending[0]["id"], approve=True, by="bob")


def test_denying_a_pending_approval_sends_nothing(env):
    settings, conn, _ = env
    run(env, [scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10)],
        approver=DeferredApprover(conn))
    pid = store.list_approvals(conn, "pending")[0]["id"]
    assert actions.resolve_approval(conn, settings, pid, approve=False, by="alice")["status"] == "denied"
    assert store.list_actions(conn) == []


def test_guardrails_are_rechecked_at_execution_time(env):
    """Approved 2 hours ago, but another offer went out meanwhile: the stale approval must NOT send."""
    settings, conn, _ = env
    run(env, [scripted_call("send_offer", customer_id="T1", message=GOOD_MSG, discount_pct=10)],
        approver=DeferredApprover(conn))
    pid = store.list_approvals(conn, "pending")[0]["id"]
    store.record_action(conn, kind="offer", customer_id="T1", message="other", discount_pct=10, run_id="other")
    out = actions.resolve_approval(conn, settings, pid, approve=True, by="alice")
    assert out["status"] == "blocked_at_execution" and len(store.list_actions(conn)) == 1


# ---------------------------------------------------------------- RAG ----------------------------------
def test_rag_retrieves_the_right_policy_section(env):
    idx = env[2]
    top = idx.search("how large can a discount be for month-to-month customers")[0]
    assert top["section"] == "Discount limits" and "15%" in top["text"]
    assert idx.search("when should I escalate a customer with many support calls")[0]["source"] == "escalation.md"
    assert idx.search("zzzqqq xylophone") == []                                 # no match -> empty, not garbage


# ---------------------------------------------------------------- tracing ------------------------------
def test_trace_file_is_written_and_secrets_are_redacted(env):
    res, _, ctx = run(env, [scripted_call("get_customer", customer_id="T1"), scripted_say("done")])
    lines = [json.loads(l) for l in Path(res.trace_path).read_text().splitlines()]
    assert lines[0]["kind"] == "run_start" and lines[-1]["kind"] == "run_end"
    assert res.summary["tool_calls"] == 1 and res.summary["total_tokens"] == 20      # token counts survive redaction
    assert redact({"Authorization": "Bearer abc", "total_tokens": 5, "nested": {"api_key": "k"}}) == \
        {"Authorization": "***", "total_tokens": 5, "nested": {"api_key": "***"}}


def test_untrusted_fields_are_flagged_to_the_model(env):
    res, _, _ = run(env, [scripted_call("get_customer", customer_id="T1"), scripted_say("done")])
    assert res.tool_calls[0]["result"]["_untrusted_fields"] == ["notes"]


# ---------------------------------------------------------------- LLM client ---------------------------
def _llm(handler, **kw):
    return OpenAICompatLLM("http://llm.test/v1", "sk-test", "m", client=httpx.Client(transport=httpx.MockTransport(handler)),
                           sleep=lambda s: None, **kw)


def test_llm_client_parses_tool_calls_and_never_sends_key_in_body():
    seen = {}

    def handler(req):
        seen["auth"], seen["body"] = req.headers["authorization"], req.content.decode()
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                             "function": {"name": "get_customer", "arguments": "{\"customer_id\": \"T1\"}"}}]}}],
            "usage": {"total_tokens": 42}})
    r = _llm(handler).chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert r.tool_calls[0].name == "get_customer" and r.usage["total_tokens"] == 42
    assert seen["auth"] == "Bearer sk-test" and "sk-test" not in seen["body"]


def test_llm_client_handles_null_content_from_reasoning_models():
    def handler(req):
        return httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {
            "content": None, "reasoning_content": "thinking..."}}], "usage": {}})
    r = _llm(handler).chat([{"role": "user", "content": "hi"}])
    assert r.content is None and r.tool_calls == []


def test_llm_client_retries_transient_errors_then_gives_up():
    n = {"c": 0}

    def flaky(req):
        n["c"] += 1
        return httpx.Response(429 if n["c"] < 3 else 200,
                              json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})
    assert _llm(flaky).chat([{"role": "user", "content": "x"}]).content == "ok" and n["c"] == 3

    with pytest.raises(LLMError, match="HTTP 503"):
        _llm(lambda req: httpx.Response(503, text="down"), max_retries=1).chat([{"role": "user", "content": "x"}])
    with pytest.raises(LLMError, match="HTTP 401"):                              # auth errors are NOT retried
        _llm(lambda req: httpx.Response(401, text="bad key")).chat([{"role": "user", "content": "x"}])


# ---------------------------------------------------------------- demo model ---------------------------
def test_demo_llm_runs_the_full_policy_flow(env):
    settings, conn, policies = env
    ctx = ToolContext(settings, conn, policies, AutoApprover(True), churn_api(), Tracer("demo"), "demo")
    res = run_agent("Review customer T1.", llm=DemoLLM(), registry=ToolRegistry(), ctx=ctx)
    assert res.status == "completed"
    assert [c["tool"] for c in res.tool_calls] == ["get_customer", "predict_churn", "search_policy", "send_offer"]
    assert store.list_actions(conn)[0]["discount_pct"] == 10


# ---------------------------------------------------------------- HTTP API -----------------------------
def test_api_defers_offers_until_a_human_approves(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from agentic import api, runner
    db = tmp_path / "api.db"
    conn = store.connect(db)
    store.init_schema(conn)
    store.insert_customer(conn, CUSTOMER)
    conn.close()
    monkeypatch.setenv("AGENT_DB", str(db))
    monkeypatch.setenv("AGENT_TRACE_DIR", str(tmp_path / "tr"))
    monkeypatch.setenv("AGENT_LLM", "demo")
    monkeypatch.setenv("CHURN_API_URL", "http://churn.test")
    monkeypatch.setattr(api.httpx, "Client", lambda **kw: churn_api())            # no real network

    c = TestClient(api.app)
    assert c.get("/health").json()["db_exists"] is True
    assert c.post("/agent/run", json={"customer_id": "T1", "mode": "auto"}).status_code == 403
    assert c.post("/agent/run", json={"customer_id": "T1; DROP"}).status_code == 422

    r = c.post("/agent/run", json={"customer_id": "T1"}).json()
    assert r["status"] == "awaiting_approval" and len(r["pending_approvals"]) == 1
    aid = r["pending_approvals"][0]["id"]
    assert store.list_actions(store.connect(db)) == []                          # nothing sent before approval

    out = c.post(f"/approvals/{aid}/decision", json={"approve": True, "by": "alice"}).json()
    assert out["status"] == "sent"
    assert c.post(f"/approvals/{aid}/decision", json={"approve": True, "by": "bob"}).status_code == 409
    assert c.post("/approvals/nope/decision", json={"approve": True, "by": "x"}).status_code == 404
