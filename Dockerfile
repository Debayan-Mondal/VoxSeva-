FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple \
    UV_SYSTEM_CERTS=1 \
    UV_HTTP_TIMEOUT=120 \
    UV_HTTP_RETRIES=10 \
    UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=10

WORKDIR /app

    # 1. Install minimal utilities, TLS certificates, and Playwright runtime dependencies
    RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libatomic1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Python dependencies from the reachable PyPI mirror using uv, with pip fallback
COPY requirements.txt .
RUN (curl -LsSf https://astral.sh/uv/install.sh | sh && /root/.local/bin/uv pip install --system --no-cache -r requirements.txt) \
    || pip install --no-cache-dir --prefer-binary --trusted-host pypi.org --trusted-host files.pythonhosted.org --timeout 120 --retries 10 -r requirements.txt \
    && rm -rf /root/.cache /root/.local/share/uv /tmp/* /var/tmp/*

# 3. Install Chromium only and its required OS dependencies, then clean apt caches
RUN playwright install --with-deps chromium \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /root/.cache /tmp/* /var/tmp/*

COPY sites.json knowledge_base.json india_services.json assistant.py app.py start.sh ./
COPY backend ./backend
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null || exit 1

CMD ["bash", "./start.sh"]
