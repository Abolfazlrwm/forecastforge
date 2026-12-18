# Runtime image for the ForecastForge CLI.
#
# The image carries the core package only: no optional extras, and nothing
# touches the network at run time. It exists so the end-to-end demo can be
# run without installing Python or any dependency:
#
#   docker build -t forecastforge .
#   docker run --rm forecastforge info
#   docker run --rm forecastforge pipeline --seed 3 --length 600 \
#       --initial-train 252 --models naive,drift
#   docker run --rm -v "$PWD/data:/work/data" forecastforge \
#       generate --symbol SPY --seed 2024 --length 504 --output data/demo/spy.csv
#
# The HTTP serving API has its own image (docker/app/Dockerfile, per ADR
# 0002) and its own compose service; experiment tracking remains a future
# phase (see the README roadmap).

# Pinned by digest; Dependabot (docker ecosystem) proposes new digests.
FROM python:3.15-slim@sha256:b70a7fb3e60ceaf202ec9643be7d05cfddd334840ec58c54cda64242d743e41d

LABEL org.opencontainers.image.title="ForecastForge" \
    org.opencontainers.image.description="Offline time-series forecasting CLI: validate, generate, engineer features, backtest, forecast." \
    org.opencontainers.image.source="https://github.com/Abolfazlrwm/forecastforge" \
    org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# The package is pure Python, so no compiler toolchain is needed beyond the
# base image; pip only fetches the Hatchling build backend during install.
WORKDIR /work
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir . \
    && python -c "import forecastforge; assert forecastforge.__version__"

# Run as an unprivileged user. Bind-mounted host directories must be
# writable by uid 1000 for outputs to land on the host; pass
# --user "$(id -u):$(id -g)" when they are not.
RUN useradd --create-home --uid 1000 forge
USER forge

ENTRYPOINT ["forecastforge"]
CMD ["info"]
