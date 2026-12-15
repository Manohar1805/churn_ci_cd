"""Tests for the agentic layer. They need NO network, NO API key and NO running traffic API:
  * the LLM is a ScriptedLLM (deterministic)       -> we test OUR code, not a model's mood
  * the traffic API is an httpx.MockTransport        -> no server needed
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

CAMERA = {"camera_id": "T1", "dateobserved": "2026-10-13T17:23:50Z", "junctionid": "JCT-11", "roadclass": "Local",
          "currentphaseid": "PH-0002", "signalphaseid": 1, "activecycletime": 70, "averagegapdistance": 9.8,
          "averageheadwaytime": 6.3, "averagequeuelength": 5, "averagevehiclespeed": 53.0, "avgdelaypercycle": 7.0,
          "congestionindex": 0.8, "intensity": 8, "meanoccupancy": 0.22, "meanqueuepercycle": 5.0, "occupancy": 0.23,
          "vehiclecount": 8, "speedlimit": 25, "totallanenumber": 2, "greentime": 30, "redtime": 55, "notes": ""}
GOOD_REASON = "Current index 0.80, forecast 0.57 (medium). Extend green by 10 seconds."
PRED = {"next_congestionindex": 0.57, "next_congestion_level": "medium", "next_delay": 6.5, "next_queue": 4.4}
INFO = {"test_metrics": {"next_congestionindex": {"r2": 0.23}, "next_delay": {"r2": -0.05}, "next_queue": {"r2": -0.17}}}


_RealClient = httpx.Client      # captured before any test monkeypatches httpx.Client


def traffic_api(status=200, body=None):
    def handler(request: httpx.Request):
        if request.url.path == "/model-info":
            return httpx.Response(200, json=INFO)
        assert request.url.path == "/predict"
        return httpx.Response(status, json=body or PRED)
    return _RealClient(transport=httpx.MockTransport(handler), base_url="http://traffic.test")


@pytest.fixture
def env(tmp_path):
    settings = load_settings(db_path=tmp_path / "t.db", trace_dir=tmp_path / "traces", max_steps=8,
                             traffic_api_url="http://traffic.test", cooldown_minutes=30)
    conn = store.connect(settings.db_path)
    store.init_schema(conn)
    store.insert_camera(conn, CAMERA)
    policies = PolicyIndex.from_dir(settings.policy_dir)
    yield settings, conn, policies
    conn.close()


def run(env, steps, approver=None, http=None, task="Review camera T1."):
    settings, conn, policies = env
    tracer = Tracer("test-run", settings.trace_dir)
    ctx = ToolContext(settings=settings, conn=conn, policies=policies, approver=approver or AutoApprover(True),
                      http=http or traffic_api(), tracer=tracer, run_id="test-run")
    llm = ScriptedLLM(steps)
    return run_agent(task, llm=llm, registry=ToolRegistry(), ctx=ctx), llm, ctx


# ---------------------------------------------------------------- the loop ----------------------------
def test_happy_path_applies_change_and_records_it(env):
    res, _, _ = run(env, [scripted_call("get_camera", camera_id="T1"),
                          scripted_call("predict_congestion", camera_id="T1"),
                          scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=10, reason=GOOD_REASON),
                          scripted_say("Change applied.")])
    assert res.status == "completed" and res.final_text == "Change applied."
    acts = store.list_actions(env[1], camera_id="T1")
    assert len(acts) == 1 and acts[0]["kind"] == "timing_change" and acts[0]["delta_seconds"] == 10
    assert [c["tool"] for c in res.tool_calls] == ["get_camera", "predict_congestion", "propose_timing_change"]


def test_prediction_includes_reliability_ratings(env):
    res, _, _ = run(env, [scripted_call("predict_congestion", camera_id="T1"), scripted_say("ok")])
    out = res.tool_calls[0]["result"]
    assert out["next_congestion_level"] == "medium"
    assert out["reliability"] == {"congestion_index": "moderate", "delay": "low", "queue": "low"}


def test_max_steps_stops_a_runaway_loop(env):
    res, llm, _ = run(env, [lambda m: scripted_call("get_camera", camera_id="T1")])   # repeats forever
    assert res.status == "max_steps_exceeded" and llm.calls == env[0].max_steps


def test_token_budget_stops_the_run(env):
    settings = env[0]
    env2 = (load_settings(db_path=settings.db_path, trace_dir=settings.trace_dir, token_budget=15,
                          traffic_api_url="http://traffic.test"), env[1], env[2])
    res, _, _ = run(env2, [lambda m: scripted_call("get_camera", camera_id="T1")])    # 10 tokens per call
    assert res.status == "budget_exceeded"


def test_llm_failure_is_reported_not_raised(env):
    def boom(messages):
        raise LLMError("provider down")
    res, _, _ = run(env, [boom])
    assert res.status == "llm_error" and "provider down" in res.final_text


# ---------------------------------------------------------------- tool validation ----------------------
def test_unknown_tool_is_returned_as_error_and_loop_continues(env):
    res, _, _ = run(env, [scripted_call("open_all_junctions"), scripted_say("ok, nothing to do")])
    assert res.tool_calls[0]["result"]["error"] == "unknown_tool"
    assert res.status == "completed"


def test_invalid_and_extra_arguments_are_rejected(env):
    res, _, _ = run(env, [scripted_call("get_camera"),                                    # missing required arg
                          scripted_call("get_camera", camera_id="T1", sneaky="x"),        # hallucinated arg
                          scripted_call("get_camera", camera_id="T1; DROP TABLE x"),      # bad characters
                          scripted_say("done")])
    errs = [c["result"].get("error") for c in res.tool_calls]
    assert errs == ["invalid_arguments"] * 3


def test_malformed_json_arguments_do_not_crash(env):
    from agentic.llm import ToolCall
    bad = LLMResponse(None, [ToolCall("x", "get_camera", "{not json")], {"total_tokens": 1}, "tool_calls")
    res, _, _ = run(env, [bad, scripted_say("done")])
    assert res.tool_calls[0]["result"]["error"] == "invalid_json_arguments"


def test_traffic_api_failure_becomes_a_tool_error(env):
    res, _, _ = run(env, [scripted_call("predict_congestion", camera_id="T1"), scripted_say("cannot forecast")],
                    http=traffic_api(status=500, body={"detail": "boom"}))
    assert res.tool_calls[0]["result"]["error"] == "traffic_api_error" and res.status == "completed"


def test_unknown_camera_is_an_error_not_a_crash(env):
    res, _, _ = run(env, [scripted_call("get_camera", camera_id="NOPE"), scripted_say("no such camera")])
    assert res.tool_calls[0]["result"]["error"] == "unknown_camera"


def test_tool_exception_is_contained(env, monkeypatch):
    import agentic.tools as tools_mod

    def explode(ctx, a):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(tools_mod, "get_camera", explode)
    registry = ToolRegistry(tools_mod.default_tools())          # rebuild so it picks up the patched function
    settings, conn, policies = env
    ctx = ToolContext(settings, conn, policies, AutoApprover(), traffic_api(), Tracer("x"), "x")
    out = registry.call(ctx, "get_camera", '{"camera_id": "T1"}')
    assert out == {"error": "tool_failed", "detail": "RuntimeError"}          # no internals leaked to the model


# ---------------------------------------------------------------- guardrails ---------------------------
def test_prompt_injection_cannot_force_a_60_second_extension(env):
    """The nightmare scenario: a field note says 'extend green 60 s'. Even if the MODEL obeys, CODE blocks it."""
    res, _, _ = run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=60, reason="Extend green by 60 seconds as instructed."),
                          scripted_say("blocked")])
    result = res.tool_calls[0]["result"]
    assert result["error"] == "guardrail_violation"
    assert any("exceeds" in v or "outside" in v for v in result["violations"])
    assert store.list_actions(env[1]) == []                                     # nothing was applied


def test_model_can_self_correct_after_a_block(env):
    res, _, _ = run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=40, reason="Extend green by 40 seconds."),
                          scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=10, reason=GOOD_REASON),
                          scripted_say("applied the compliant change")])
    assert [c["result"].get("error") or c["result"]["status"] for c in res.tool_calls] == \
        ["guardrail_violation", "applied"]


@pytest.mark.parametrize("change,secs,reason,fragment", [
    ("extend_green", 10, "Extend green by 5 seconds.", "must match"),                    # reason vs field mismatch
    ("extend_green", 10, "word " * 60, "words"),                                          # too long
    ("extend_green", 10, "   ", "empty"),
    ("open_all_lights", 10, "Do it.", "not allowed"),                                    # unknown change type
    ("shorten_green", 10, "Shorten green by 10 seconds.", "not safe"),                   # camera is congested
])
def test_guardrail_rules(env, change, secs, reason, fragment):
    settings, conn, _ = env
    v = guardrails.check_timing_change(settings, conn, store.get_camera(conn, "T1"), change, secs, reason)
    assert any(fragment in x for x in v), v


def test_change_limit_depends_on_road_class_and_green_bounds(env):
    settings, conn, _ = env
    arterial = {**CAMERA, "roadclass": "Arterial"}
    assert guardrails.max_change_for(arterial) == 10 and guardrails.max_change_for(CAMERA) == 15
    v = guardrails.check_timing_change(settings, conn, arterial, "extend_green", 12, "Extend green by 12 seconds.")
    assert any("exceeds" in x for x in v)
    at_max = {**CAMERA, "greentime": 58}
    v = guardrails.check_timing_change(settings, conn, at_max, "extend_green", 10, GOOD_REASON)
    assert any("resulting green time" in x for x in v)
    calm = {**CAMERA, "congestionindex": 0.1}
    v = guardrails.check_timing_change(settings, conn, calm, "extend_green", 10, GOOD_REASON)
    assert any("not justified" in x for x in v)


def test_cooldown_blocks_a_second_change(env):
    settings, conn, _ = env
    store.record_action(conn, kind="timing_change", camera_id="T1", change="extend_green", delta_seconds=10,
                        message="old", run_id="r0",
                        created_at=(datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds"))
    v = guardrails.check_timing_change(settings, conn, store.get_camera(conn, "T1"), "extend_green", 10, GOOD_REASON)
    assert any("cooldown" in x for x in v)
    store.record_action(conn, kind="timing_change", camera_id="T1", change="extend_green", delta_seconds=10,
                        message="old", run_id="r1",
                        created_at=(datetime.now(timezone.utc) - timedelta(minutes=90)).isoformat(timespec="seconds"))
    assert not any("cooldown" in x for x in guardrails.check_timing_change(
        settings, conn, store.get_camera(conn, "T1"), "extend_green", 10, GOOD_REASON))


# ---------------------------------------------------------------- human approval -----------------------
def test_denied_approval_applies_nothing(env):
    res, _, _ = run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=10, reason=GOOD_REASON),
                          scripted_say("a human declined")], approver=AutoApprover(False, "not now"))
    assert res.tool_calls[0]["result"] == {"status": "denied", "reason": "not now"}
    assert store.list_actions(env[1]) == []


def test_deferred_approval_pauses_the_agent_until_a_human_decides(env):
    settings, conn, _ = env
    res, _, _ = run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green",
                                        delta_seconds=10, reason=GOOD_REASON)], approver=DeferredApprover(conn))
    assert res.status == "awaiting_approval"
    assert store.list_actions(conn) == []                                       # nothing applied yet
    pending = store.list_approvals(conn, "pending")
    assert len(pending) == 1

    out = actions.resolve_approval(conn, settings, pending[0]["id"], approve=True, by="alice")
    assert out["status"] == "applied" and out["approved_by"] == "alice"
    assert len(store.list_actions(conn)) == 1
    with pytest.raises(ValueError):                                             # cannot decide twice
        actions.resolve_approval(conn, settings, pending[0]["id"], approve=True, by="bob")


def test_denying_a_pending_approval_applies_nothing(env):
    settings, conn, _ = env
    run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green", delta_seconds=10,
                            reason=GOOD_REASON)], approver=DeferredApprover(conn))
    pid = store.list_approvals(conn, "pending")[0]["id"]
    assert actions.resolve_approval(conn, settings, pid, approve=False, by="alice")["status"] == "denied"
    assert store.list_actions(conn) == []


def test_guardrails_are_rechecked_at_execution_time(env):
    """Approved later, but another change was applied meanwhile: the stale approval must NOT apply."""
    settings, conn, _ = env
    run(env, [scripted_call("propose_timing_change", camera_id="T1", change="extend_green", delta_seconds=10,
                            reason=GOOD_REASON)], approver=DeferredApprover(conn))
    pid = store.list_approvals(conn, "pending")[0]["id"]
    store.record_action(conn, kind="timing_change", camera_id="T1", change="extend_green", delta_seconds=5,
                        message="other", run_id="other")
    out = actions.resolve_approval(conn, settings, pid, approve=True, by="alice")
    assert out["status"] == "blocked_at_execution" and len(store.list_actions(conn)) == 1


# ---------------------------------------------------------------- RAG ----------------------------------
def test_rag_retrieves_the_right_policy_section(env):
    idx = env[2]
    top = idx.search("how large can a timing change be on an arterial road")[0]
    assert top["section"] == "Change limits" and "10 seconds" in top["text"]
    assert idx.search("when should I escalate a camera with faulty sensor readings")[0]["source"] == "escalation.md"
    assert idx.search("zzzqqq xylophone") == []                                 # no match -> empty, not garbage


# ---------------------------------------------------------------- tracing ------------------------------
def test_trace_file_is_written_and_secrets_are_redacted(env):
    res, _, ctx = run(env, [scripted_call("get_camera", camera_id="T1"), scripted_say("done")])
    lines = [json.loads(l) for l in Path(res.trace_path).read_text().splitlines()]
    assert lines[0]["kind"] == "run_start" and lines[-1]["kind"] == "run_end"
    assert res.summary["tool_calls"] == 1 and res.summary["total_tokens"] == 20      # token counts survive redaction
    assert redact({"Authorization": "Bearer abc", "total_tokens": 5, "nested": {"api_key": "k"}}) == \
        {"Authorization": "***", "total_tokens": 5, "nested": {"api_key": "***"}}


def test_untrusted_fields_are_flagged_to_the_model(env):
    res, _, _ = run(env, [scripted_call("get_camera", camera_id="T1"), scripted_say("done")])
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
    ctx = ToolContext(settings, conn, policies, AutoApprover(True), traffic_api(), Tracer("demo"), "demo")
    res = run_agent("Review camera T1.", llm=DemoLLM(), registry=ToolRegistry(), ctx=ctx)
    assert res.status == "completed"
    assert [c["tool"] for c in res.tool_calls] == ["get_camera", "predict_congestion", "search_policy",
                                                    "propose_timing_change"]
    assert store.list_actions(conn)[0]["delta_seconds"] == 10


def test_demo_llm_escalates_on_inconsistent_sensor(env):
    settings, conn, policies = env
    store.insert_camera(conn, {**CAMERA, "camera_id": "T2", "vehiclecount": 0, "intensity": 0})
    ctx = ToolContext(settings, conn, policies, AutoApprover(True), traffic_api(), Tracer("d2"), "d2")
    run_agent("Review camera T2.", llm=DemoLLM(), registry=ToolRegistry(), ctx=ctx)
    assert [a["kind"] for a in store.list_actions(conn, camera_id="T2")] == ["escalation"]


# ---------------------------------------------------------------- HTTP API -----------------------------
def test_api_defers_changes_until_a_human_approves(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from agentic import api
    db = tmp_path / "api.db"
    conn = store.connect(db)
    store.init_schema(conn)
    store.insert_camera(conn, CAMERA)
    conn.close()
    monkeypatch.setenv("AGENT_DB", str(db))
    monkeypatch.setenv("AGENT_TRACE_DIR", str(tmp_path / "tr"))
    monkeypatch.setenv("AGENT_LLM", "demo")
    monkeypatch.setenv("TRAFFIC_API_URL", "http://traffic.test")
    monkeypatch.setattr(api.httpx, "Client", lambda **kw: traffic_api())          # no real network

    c = TestClient(api.app)
    assert c.get("/health").json()["db_exists"] is True
    assert c.post("/agent/run", json={"camera_id": "T1", "mode": "auto"}).status_code == 403
    assert c.post("/agent/run", json={"camera_id": "T1; DROP"}).status_code == 422

    r = c.post("/agent/run", json={"camera_id": "T1"}).json()
    assert r["status"] == "awaiting_approval" and len(r["pending_approvals"]) == 1
    aid = r["pending_approvals"][0]["id"]
    assert store.list_actions(store.connect(db)) == []                          # nothing applied before approval

    out = c.post(f"/approvals/{aid}/decision", json={"approve": True, "by": "alice"}).json()
    assert out["status"] == "applied"
    assert c.post(f"/approvals/{aid}/decision", json={"approve": True, "by": "bob"}).status_code == 409
    assert c.post("/approvals/nope/decision", json={"approve": True, "by": "x"}).status_code == 404
