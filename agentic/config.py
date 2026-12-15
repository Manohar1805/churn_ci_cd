"""All configuration in one place.

Everything comes from environment variables, so the same code runs on a laptop, in Docker and in CI.
The LLM API key is read from the environment ONLY: it is never stored in a file, a trace or a log.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    llm_api_key: str          # NVIDIA_API_KEY (empty -> no live LLM; the demo LLM still works)
    llm_base_url: str         # any OpenAI-compatible endpoint
    llm_model: str
    traffic_api_url: str      # the congestion-forecast FastAPI service (the agent's "predict" tool)
    db_path: Path             # SQLite: cameras (latest readings), actions (simulated outbox), approvals
    trace_dir: Path           # one JSONL file per agent run
    policy_dir: Path          # markdown documents the agent retrieves from
    max_steps: int            # hard stop for the agent loop (runaway protection)
    token_budget: int         # hard stop on total tokens per run (cost protection)
    cooldown_minutes: int     # do not change the same camera's signal timing twice within N minutes
    max_reason_words: int
    http_timeout: float

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key)


def load_settings(**overrides) -> Settings:
    """Read the environment at call time (not import time) so tests can change it."""
    s = Settings(
        llm_api_key=os.getenv("NVIDIA_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        llm_model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        # 127.0.0.1, not "localhost": on Windows "localhost" tries IPv6 first and adds a ~2s delay per connection
        traffic_api_url=os.getenv("TRAFFIC_API_URL", "http://127.0.0.1:8000"),
        db_path=Path(os.getenv("AGENT_DB", ROOT / "data" / "agent.db")),
        trace_dir=Path(os.getenv("AGENT_TRACE_DIR", ROOT / "agentic" / "traces")),
        policy_dir=Path(os.getenv("AGENT_POLICY_DIR", ROOT / "agentic" / "policies")),
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
        token_budget=int(os.getenv("AGENT_TOKEN_BUDGET", "20000")),
        cooldown_minutes=int(os.getenv("AGENT_COOLDOWN_MINUTES", "30")),
        max_reason_words=int(os.getenv("AGENT_MAX_WORDS", "40")),
        http_timeout=float(os.getenv("AGENT_HTTP_TIMEOUT", "30")),
    )
    return replace(s, **overrides) if overrides else s
