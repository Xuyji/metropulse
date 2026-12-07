# MetroPulse API + app image. Data and generated reports are mounted read-only at runtime
# (they are built locally by the pipeline; see docs/app.md). One image, two commands.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" \
    METROPULSE_PROFILE=study METROPULSE_RELIABILITY_PROFILE=pilot MLFLOW_DISABLE_AGENT_HINT=1

# Dependencies first (cached layer), exactly as pinned in uv.lock.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --extra ml --extra opt --extra api --extra app

COPY src ./src
COPY app ./app
COPY configs ./configs
COPY docs ./docs
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev --extra ml --extra opt --extra api --extra app

RUN useradd --create-home --uid 10001 metropulse
USER metropulse

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "metropulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
