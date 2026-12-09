FROM python:3.11.9-slim-bookworm AS builder
WORKDIR /build
COPY pyproject.toml requirements.lock ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.lock .

FROM python:3.11.9-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 agile
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels agile-forecaster \
    && python -c "import agile.api.main, agile.models.lgbm, agile.pipeline" \
    && rm -rf /wheels
COPY --chown=agile:agile config ./config
COPY --chown=agile:agile dashboard ./dashboard
COPY --chown=agile:agile .streamlit ./.streamlit
RUN mkdir -p /app/data/raw /app/data/processed /app/models /app/reports \
    && chown -R agile:agile /app
ENV AGILE_CONFIG=/app/config/settings.yaml PYTHONUNBUFFERED=1
USER agile
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --start-period=20s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "agile.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
