#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1

PY_CMD="${PAPER_AI_PYTHON:-}"
if [[ -z "$PY_CMD" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PY_CMD=".venv/bin/python"
  else
    PY_CMD="python3"
  fi
fi

if [[ $# -eq 0 ]]; then
  echo "Starting HoloCadence-1D / ProseShield Paper AI Detector v2.0.0 Web UI at http://127.0.0.1:8765/"
  exec "$PY_CMD" -B -m paper_ai_detector serve --host 127.0.0.1 --port 8765
else
  exec "$PY_CMD" -B -m paper_ai_detector "$@"
fi
