FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=10

WORKDIR /app

# 1. Install minimal system utility needed for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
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

COPY sites.json backend.py app.py start.sh ./
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8000 8501

CMD ["bash", "./start.sh"]
