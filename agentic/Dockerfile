# Agent service image. Build context is the repo root:  docker build -f agentic/Dockerfile -t traffic-agent:1.0 .
FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-agent.txt .
RUN pip install -r requirements-agent.txt
COPY agentic ./agentic
RUN useradd -m appuser && mkdir -p /data /srv/agentic/traces && chown -R appuser /srv /data
USER appuser
ENV AGENT_DB=/data/agent.db AGENT_TRACE_DIR=/srv/agentic/traces
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8100/health')"
CMD ["uvicorn", "agentic.api:app", "--host", "0.0.0.0", "--port", "8100"]
