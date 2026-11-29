#!/usr/bin/env bash
set -u

echo "[VoxSeva] Starting FastAPI backend on port 8000..."
python3 -m uvicorn backend:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

echo "[VoxSeva] Waiting for backend /health (timeout: 15s)..."
READY=0
for i in $(seq 1 15); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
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

echo "[VoxSeva] Starting Streamlit frontend on port 8501..."
exec python3 -m streamlit run app.py \
  --server.port 8501 \
  --server.address 0.0.0.0 \
  --server.headless true
