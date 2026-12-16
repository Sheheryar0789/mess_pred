# ---------------------------------------------------------------------------
# Stage 1 - builder: install Python dependencies into an isolated virtualenv.
# Only requirements.txt is copied first so the (slow) dependency layer is cached
# until the requirements actually change.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 180 --retries 10 -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 - trainer: bake a freshly trained model into the image so the API is
# self-contained (artifacts/ is git-ignored, so it never exists in a clone).
# The webhook is blanked in this build-stage copy only (the repo file is
# untouched), so image builds don't post Discord notifications.
# ---------------------------------------------------------------------------
FROM builder AS trainer
WORKDIR /app
COPY generate_mess_data.py model.py ml_checks.py predictor.py main.py ./
COPY flows ./flows
COPY datasets ./datasets
ENV PREFECT_HOME=/tmp/prefect \
    PREFECT_API_URL=
RUN sed -i 's|^DISCORD_WEBHOOK_URL = .*|DISCORD_WEBHOOK_URL = ""|' flows/training_flow.py \
 && python flows/training_flow.py \
        --data datasets/mess_dataset.csv \
        --model-out artifacts/mess_models.joblib \
        --output-dir artifacts

# ---------------------------------------------------------------------------
# Stage 3 - runtime: slim image, non-root user, health check.
# ---------------------------------------------------------------------------
# Reuse the installed environment without storing a second copy of it.
FROM builder AS runtime

LABEL org.opencontainers.image.title="mess-predictor" \
      org.opencontainers.image.description="FastAPI service for university mess food quantity and shortage-risk prediction" \
      org.opencontainers.image.source="https://github.com/Sheheryar0789/mess_pred"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREFECT_HOME=/tmp/prefect \
    MODEL_PATH=/app/artifacts/mess_models.joblib \
    PORT=8000

RUN groupadd --system --gid 10001 app \
 && useradd  --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --chown=app:app generate_mess_data.py model.py ml_checks.py predictor.py main.py ./
COPY --chown=app:app flows ./flows
COPY --chown=app:app datasets ./datasets
COPY --from=trainer --chown=app:app /app/artifacts ./artifacts
COPY --chown=app:app frontend ./frontend

USER app
EXPOSE 8000

# python (not curl) so no extra package is needed in the slim image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4).status==200 else 1)"

CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
