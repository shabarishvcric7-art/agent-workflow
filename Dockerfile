FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy application files first (needed for installing local packages)
COPY data/ ./data/

# Install aos-multiplexer from bundled source (--no-deps: requirements.txt
# manages langchain).
#
# NOT installed from git here, unlike Dockerfile.backend-base: this Dockerfile is
# built at deploy time inside a Kaniko job, where MULTIPLEXER_TOKEN is not
# available (it is a build-time arg of the agentbuilder-be image, not a runtime
# env var). So this fallback path depends on data/aos-multiplexer/ being kept
# current — see the version check below, which fails the build if it has gone
# stale rather than silently shipping an old multiplexer. The floor is 0.5.8,
# the first release with no 4096-token max_tokens default: an older bundle
# fails here instead of shipping replies that stop at 4,096 tokens.
RUN pip install --no-cache-dir --no-deps /app/data/aos-multiplexer/ && \
    python - <<'PY'
import re
import sys
from importlib.metadata import PackageNotFoundError, version

MINIMUM = (0, 5, 8)
# The distribution is "kivor-multiplexer" from 0.5.x on (import name
# aos_multiplexer); older bundles called it "aos-multiplexer".
found = None
for dist in ("kivor-multiplexer", "aos-multiplexer"):
    try:
        found = version(dist)
        break
    except PackageNotFoundError:
        continue
if found is None:
    sys.exit("ERROR: the bundled multiplexer did not install (data/aos-multiplexer/)")
if tuple(int(p) for p in re.findall(r"\d+", found)[:3]) < MINIMUM:
    sys.exit(
        f"ERROR: bundled aos-multiplexer is {found}, need >= "
        f"{'.'.join(map(str, MINIMUM))}.\n"
        "data/aos-multiplexer/ has drifted behind the platform image and is "
        "missing features the app expects (no 4096-token reply cap, "
        "ReasoningResponsesChatLLM).\n"
        "Refresh it from the multiplexer repo's 'dev' branch (Azure DevOps), or build via "
        "Dockerfile.backend-base which installs from git directly."
    )
print(f"bundled aos-multiplexer {found} OK")
PY

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --force-reinstall "pydantic~=2.12.5" "pydantic-settings==2.12.0" \
    && if [ -d "/app/data/packages" ]; then \
        for wheel in /app/data/packages/*.whl; do \
            if [ -f "$wheel" ]; then \
                pip install --no-cache-dir "$wheel"; \
            fi \
        done; \
        for tar in /app/data/packages/*.tar.gz; do \
            if [ -f "$tar" ]; then \
                pip install --no-cache-dir "$tar"; \
            fi \
        done; \
    fi

# Copy remaining application files
COPY app.py .
COPY celery_config.py .
COPY celery_tasks.py .
COPY src/ ./src/

# Bake template_config.json into the image root for direct access
COPY data/template_config.json /app/template_config.json

# Create necessary directories
RUN mkdir -p /app/data /app/logs \
    && useradd --system --no-create-home --shell /bin/false aos \
    && chown -R aos:aos /app
USER aos

# Expose port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV HOST=0.0.0.0
ENV PORT=8000

# Run the application
CMD ["python", "app.py"]
