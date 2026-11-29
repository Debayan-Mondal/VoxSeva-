#!/usr/bin/env bash
set -Eeuo pipefail

BACKEND_PORT="${BACKEND_PORT:-8000}"
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"
BACKEND_PID=""

cleanup() {
  if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
    wait "$BACKEND_PID" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT INT TERM

echo "[VoxSeva] Starting FastAPI backend on port ${BACKEND_PORT}..."
python3 -m uvicorn backend:app --host 0.0.0.0 --port "${BACKEND_PORT}" &
BACKEND_PID=$!

echo "[VoxSeva] Waiting for backend /health (timeout: 15s)..."
READY=0
for i in $(seq 1 15); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    echo "[VoxSeva] Backend is ready."
    READY=1
    break
  fi
  if ! kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    echo "[VoxSeva] Backend process exited early; continuing to start Streamlit anyway."
    break
  fi
  sleep 1
done

if [ "$READY" -eq 0 ]; then
  echo "[VoxSeva] Backend did not respond within timeout; starting Streamlit anyway."
fi

echo "[VoxSeva] Starting Streamlit frontend on port ${STREAMLIT_PORT}..."
python3 -m streamlit run app.py \
  --server.port "${STREAMLIT_PORT}" \
  --server.address 0.0.0.0 \
  --server.headless true
