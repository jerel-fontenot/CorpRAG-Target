# ALGORITHM SUMMARY:
# Multi-stage Dockerfile utilizing Astral's `uv` for lightning-fast, reproducible builds.
# 1. Builder Stage: Installs `uv`, copies the project configuration, and compiles the 
#    virtual environment with all dependencies.
# 2. Runtime Stage: Copies the compiled environment and the `src/` directory into a 
#    lean Python slim image, keeping the final container size minimal.
# 
# TECHNOLOGY QUIRKS:
# - uv Integration: We use the standalone `uv` binary image to construct the environment, 
#   which is significantly faster and more deterministic than standard `pip`.
# - ARM64 Compatibility: The `python:3.12-slim` base image natively supports Oracle's 
#   Ampere A1 (linux/arm64) architecture.

# --- Stage 1: Builder ---
FROM ghcr.io/astral-sh/uv:latest AS builder
WORKDIR /app

# Enable bytecode compilation for faster startup
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock ./
# Install dependencies into a virtual environment (excluding the project itself for now)
RUN uv sync --frozen --no-install-project --no-dev

# Copy the rest of the application
COPY src/ ./src/
# Install the project into the virtual environment
RUN uv sync --frozen --no-dev

# --- Stage 2: Runtime ---
FROM python:3.12-slim
WORKDIR /app

# Copy the virtual environment from the builder
COPY --from=builder /app/.venv /app/.venv
# Copy the source code and configuration
COPY src/ ./src/
COPY config/ ./config/

# Ensure Python uses the virtual environment
ENV PATH="/app/.venv/bin:$PATH"
# Prevent Python from buffering stdout/stderr (crucial for Docker logs)
ENV PYTHONUNBUFFERED=1

# Expose the FastAPI port
EXPOSE 8000

# Boot the API
CMD ["uvicorn", "corprag.main:app", "--host", "0.0.0.0", "--port", "8000"]