#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-10009}"
BACKEND_URL="${IMG2DRAW_BACKEND_URL:-http://10.225.32.9:10009}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python3}"

fuser -k "${PORT}/tcp" 2>/dev/null || true
sleep 1
nohup "$PYTHON_BIN" -u -m img2draw.web.frontend_proxy \
  --host 0.0.0.0 \
  --port "$PORT" \
  --backend-url "$BACKEND_URL" > /apps/home/cv/auto-draw/frontend_10009.log 2>&1 < /dev/null &
echo "Started Img2Draw Frontend PID=$! on 0.0.0.0:${PORT} -> ${BACKEND_URL}"
