FROM ubuntu:24.04
# libgomp1 is LightGBM's threading runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --break-system-packages uv==0.11.32
ENV UV_PYTHON=/usr/bin/python3 UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups
COPY models ./models
RUN useradd app && mkdir /state && chown app /state
USER app
ENV TRIAGE_DB=/state/events.sqlite PATH=/app/.venv/bin:$PATH
VOLUME /state
EXPOSE 8000
# one worker: feature state is held in this process
CMD ["uvicorn", "triage.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
