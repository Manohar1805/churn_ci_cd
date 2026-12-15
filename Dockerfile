FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# pin the SAME sklearn version used in training (pickles are version-sensitive)
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
COPY src ./src
COPY app ./app
COPY models/congestion_pipelines.joblib models/congestion_metadata.json ./models/
RUN useradd -m appuser && chown -R appuser /srv
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.congestion_api:app", "--host", "0.0.0.0", "--port", "8000"]
