FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=10

WORKDIR /app

# 1. Install minimal utilities and Playwright runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends curl libatomic1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Python dependencies with extended timeout/retries and binary preference
COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary --timeout 120 --retries 10 -r requirements.txt \
    && rm -rf /root/.cache /tmp/* /var/tmp/*

# 3. Install Chromium only and its required OS dependencies, then clean apt caches
RUN playwright install --with-deps chromium \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /root/.cache /tmp/* /var/tmp/*

COPY sites.json knowledge_base.json india_services.json backend.py assistant.py app.py start.sh ./
COPY backend ./backend
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null || exit 1

CMD ["bash", "./start.sh"]
