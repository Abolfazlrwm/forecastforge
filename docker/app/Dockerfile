# Runtime image for the ForecastForge stateless HTTP serving API (ADR 0002).
#
# The image installs the package with the `serving` extra (FastAPI and
# uvicorn) and starts the API on :8000. Nothing is cached between
# requests by design — every forecast request carries the history it is
# computed from, so the image has no state to manage and no volume to
# mount:
#
#   docker build --file docker/app/Dockerfile --tag forecastforge-serving .
#   docker run --rm -p 8000:8000 forecastforge-serving
#   curl -s http://localhost:8000/v1/health
#   curl -s -X POST http://localhost:8000/v1/forecast \
#       -H 'Content-Type: application/json' \
#       -d '{"series": [{"timestamp": "2026-12-01T00:00:00Z", "close": 100},
#                        {"timestamp": "2026-12-02T00:00:00Z", "close": 101}],
#            "model": "naive", "horizon": 3}'
#
# Models behind the optional `[models]` extra (ETS, ARIMA, LightGBM) are
# not part of this image on purpose: the core image stays small and
# /v1/models reports what the running server can serve, and a 503 with
# the extra to install is the documented answer for the rest.

# Pinned by digest; Dependabot (docker ecosystem) proposes new digests.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

LABEL org.opencontainers.image.title="ForecastForge Serving" \
    org.opencontainers.image.description="Stateless HTTP forecasting API: fit-per-request, no stored state (ADR 0002)." \
    org.opencontainers.image.source="https://github.com/Abolfazlrwm/forecastforge" \
    org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Pure-Python package plus FastAPI/uvicorn: no compiler toolchain needed.
WORKDIR /work
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir ".[serving]" \
    && python -c "import forecastforge; assert forecastforge.__version__" \
    && python -c "from forecastforge.serving import create_app; create_app()"

# Run as an unprivileged user, mirroring the CLI image.
RUN useradd --create-home --uid 1000 forge
USER forge

EXPOSE 8000

# Bind to 0.0.0.0 so the container is reachable from the host bridge;
# exactly one worker keeps the process model stateless and observable.
ENTRYPOINT ["python", "-m", "uvicorn", "forecastforge.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["python", "-c", \
         "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=3)"]
