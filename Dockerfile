FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=10

WORKDIR /app

# Install curl for healthcheck, Python dependencies, and Chromium-only Playwright in minimal layers
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && pip install --no-cache-dir -r requirements.txt \
    && playwright install --with-deps chromium \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /root/.cache /tmp/* /var/tmp/*

COPY sites.json backend.py app.py start.sh ./
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8000 8501

CMD ["bash", "./start.sh"]
