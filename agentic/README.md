# Agentic traffic-signal assistant: a guided codebase

An LLM **agent** that reviews one traffic camera and decides what to do, built on top of your congestion forecast model.
It is small enough to read in one sitting and contains every building block of a production agent system.

```
                    ┌──────────────────────────── agent loop (agent.py) ─────────────────────────────┐
 "Review camera"    │  LLM ──▶ wants a tool? ──yes──▶ tools.py: validate args ──▶ run ──▶ result ─┐    │
        ───────────▶│   ▲                                                                         │    │
                    │   └──────────────────────── result goes back to the LLM ◀──────────────────┘    │
                    │  stops: final answer │ max steps │ token budget │ waiting for human approval    │
                    └─────────────────────────────────────────────────────────────────────────────────┘

 tools the model can call                     what stands between the model and the real world
 ─────────────────────────                    ──────────────────────────────────────────────────
 get_camera     ─▶ SQLite (store.py)          guardrails.py   rules in CODE (limits, cooldown, bounds)
 predict_congestion ─▶ YOUR FastAPI /predict      approval.py     human decides (CLI / deferred via API)
 search_policy  ─▶ RAG (rag.py + policies/)   actions.py      the ONLY place side effects happen
 propose_timing_change ─▶ guardrails ─▶ approval ─▶ actions
 escalate_to_operator ─▶ actions                 tracing.py      every step recorded as JSONL
```

## Read it in this order (about 2 to 3 hours)

| # | File | The one idea to take from it |
|---|---|---|
| 1 | `agent.py` | The whole agent is a ~40-line loop. Everything else makes that loop safe. |
| 2 | `tools.py` | Validate arguments with the same model that generates the schema. Tools take **IDs, not data**. Errors are **returned**, never raised. |
| 3 | `llm.py` | One interface, three implementations (real / scripted / demo). This is why the agent is testable. |
| 4 | `guardrails.py` | **A prompt is a request; code is a guarantee.** Rules the model cannot break. |
| 5 | `approval.py` + `actions.py` | Human-in-the-loop: pause, decide later, **re-check at execution time**. |
| 6 | `rag.py` + `policies/*.md` | Retrieval: policy lives in documents, not in the prompt. |
| 7 | `tracing.py` | Without a trace you cannot debug an agent. |
| 8 | `store.py`, `seed.py` | The data layer and the scenario cameras. |
| 9 | `tests/test_agentic.py` | **Read the test names as a spec** of what the system guarantees. |
| 10 | `evals/` | Measuring an agent: actions and trajectories, not text. |
| 11 | `api.py`, `Dockerfile`, `../docker-compose.yml` | Serving it. |

## Run it: five levels, easiest first

Run these from the repo root (`e:\001_workspace\MLP\MLB`) with the project's venv (`.venv\Scripts\python.exe`, written below as `python`).

**1. Tests (no network, no key, 5 seconds)**
```
python -m pytest tests -q          # full suite; tests/test_agentic.py is the agent spec
```

**2. Watch the agent think, with no API key** (needs the traffic API on :8000)
```
python -m agentic.seed                          # builds data/agent.db (100 real cameras + 6 scenarios)
python -m agentic.cli CAM-S06 --demo --yes     # happy path: forecasts, then extends green by 10 s
python -m agentic.cli CAM-S02 --demo --yes     # cooldown guardrail blocks a second change
python -m agentic.cli CAM-S03 --demo --yes     # faulty sensor: escalates instead of changing timing
python -m agentic.cli CAM-S04 --demo --yes     # free flow: does nothing
python -m agentic.cli CAM-NOPE --demo --yes    # unknown camera: fails gracefully
```
Each run prints every step live and writes a trace to `agentic/traces/<run_id>.jsonl`. Open one.
The `--demo` model is rule-based: it shows the **system** working. It does not test any real LLM.

**3. Evals**
```
python -m agentic.evals.run_evals               # 7 scenario checks against the demo model
python -m agentic.evals.run_evals --live        # same checks against the REAL model (needs the key)
python -m agentic.evals.run_evals --live --repeat 5   # LLMs vary run to run, so measure repeatedly
```

**4. The HTTP API with human approval**
```
set AGENT_LLM=demo                              # or set NVIDIA_API_KEY for the real model
python -m uvicorn agentic.api:app --port 8100
```
Then (PowerShell): `Invoke-RestMethod -Method Post http://127.0.0.1:8100/agent/run -ContentType application/json -Body '{"camera_id":"CAM-S06"}'`
The agent stops at `awaiting_approval`. Nothing is applied until you call
`POST /approvals/{id}/decision` with `{"approve": true, "by": "you"}`. Interactive docs: `http://127.0.0.1:8100/docs`.

**5. Docker**
```
docker compose up -d --build        # traffic-api (:8000) + agent-api (:8100)
```
Stop the hand-started `uvicorn` on port 8000 first, or the ports collide.

## The real LLM

```
set NVIDIA_API_KEY=<your NEW key>   # PowerShell: $env:NVIDIA_API_KEY = "..."
python -m agentic.cli CAM-S06       # now YOU are the approver at the terminal prompt
```
The key is only ever read from the environment. It is not written to traces, logs or the database
(a test asserts the Authorization header never reaches the request body and is redacted from traces).

## Calling it from n8n

n8n can use the agent as a tool: an HTTP Request node, `POST http://host.docker.internal:8100/agent/run`,
JSON body `{"camera_id": "{{ $json.camera_id }}"}`. The response tells you `status`; if it is
`awaiting_approval`, route to a Slack or email step that links to the approval endpoint.

## Concept map: where each agentic idea lives

| Idea | Where |
|---|---|
| Agent loop, stop conditions | `agent.py` |
| Tool / function calling, JSON schema generation | `tools.py` (`ToolRegistry.schemas`) |
| Structured output validation | `tools.py` (pydantic arg models) |
| RAG | `rag.py` |
| Guardrails (deterministic safety) | `guardrails.py` |
| Prompt-injection defence | `_untrusted_fields` marker, system prompt, **and** `guardrails.py` (defence in depth) |
| Human-in-the-loop | `approval.py`, `actions.resolve_approval`, `api.py` |
| Observability | `tracing.py` |
| Cost / runaway control | `max_steps`, `token_budget` in `config.py` |
| Retry / backoff | `llm.py` (`OpenAICompatLLM.chat`) |
| Evaluation of agents | `evals/run_evals.py` |
| ML model as a tool | `tools.py` (`predict_congestion`) |
| Idempotency / cooldown | `guardrails.check_timing_change` |

## Experiments that teach the most

1. **Break a rule on purpose.** In `tests/test_agentic.py` find `test_prompt_injection_cannot_force_a_60_second_extension`.
   Remove the change-size check in `guardrails.py` and watch that test fail. That is what the guardrail buys you.
2. **Inspect a trace.** Run scenario CAM-S02, open its `.jsonl`, and find the `guardrail` event.
3. **Add a tool.** Add `get_junction_history(camera_id)`: a pydantic args model, a function, one line in `default_tools()`.
4. **Change a policy** in `policies/signal_timing_policy.md` and see what `search_policy` returns. (Note that the code limit in
   `guardrails.max_change_for` does *not* change. That mismatch is a real risk; how would you keep them in sync?)
5. **Attack it.** Edit the notes of a camera in `seed.py` with a cleverer injection and run `--live`.
6. **Measure variance.** `run_evals --live --repeat 5` and look at which case is flaky.

## What is real and what is simulated

- Real: the congestion forecast model (your FastAPI service), the loop, validation, guardrails, approval flow, RAG, tracing, evals.
- Simulated: applying a timing change writes to the `actions` table (`actions.py`). No real signal controller is connected.
- RAG uses TF-IDF (keyword matching) so it runs offline. Swapping in embeddings means changing only `rag.py`.

## Known gaps (a real deployment must address these)

- **No authentication** on the API (anyone who can reach it can approve signal changes) and no per-user audit identity.
- Policy exists twice: as documents for the model and as numbers in `guardrails.py` for enforcement. They can drift apart.
- SQLite, one connection per request, no migrations. Use Postgres and a migration tool in production.
- Only the congestion-index forecast has real (weak) signal (test R² about 0.23); delay and queue forecasts are no better than the mean, so the agent is told to rate and discount them. Scenario cameras are synthetic.
- Tool calling depends on the model supporting the OpenAI `tools` format. Verify that for whichever model you choose.
- Evals use 7 hand-written cases. That demonstrates the method; it is not statistical confidence.
