#!/usr/bin/env bash
set -Eeuo pipefail

BACKEND_PORT="${BACKEND_PORT:-8000}"
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"
BACKEND_STARTUP_TIMEOUT="${BACKEND_STARTUP_TIMEOUT:-30}"
BACKEND_PID=""

cleanup() {
  if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
    wait "$BACKEND_PID" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT INT TERM

echo "[VoxSeva] Starting FastAPI backend on port ${BACKEND_PORT}..."
python3 -m uvicorn backend.api:app --host 0.0.0.0 --port "${BACKEND_PORT}" &
BACKEND_PID=$!

echo "[VoxSeva] Waiting for backend /health (timeout: ${BACKEND_STARTUP_TIMEOUT}s)..."
READY=0
for i in $(seq 1 "${BACKEND_STARTUP_TIMEOUT}"); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    echo "[VoxSeva] Backend is ready."
    READY=1
    break
  fi
  if ! kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    echo "[VoxSeva] Backend process exited before becoming healthy; refusing to start Streamlit."
    wait "$BACKEND_PID" || true
    exit 1
  fi
  sleep 1
done

if [ "$READY" -eq 0 ]; then
  echo "[VoxSeva] Backend did not respond within ${BACKEND_STARTUP_TIMEOUT}s; refusing to start Streamlit."
  exit 1
fi

echo "[VoxSeva] Starting Streamlit frontend on port ${STREAMLIT_PORT}..."
python3 -m streamlit run app.py \
  --server.port "${STREAMLIT_PORT}" \
  --server.address 0.0.0.0 \
  --server.headless true
