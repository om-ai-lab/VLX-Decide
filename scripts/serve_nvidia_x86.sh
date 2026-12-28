#!/usr/bin/env bash
# Start the VLX-Decide HTTP server inside the NVIDIA x86_64 container.
#
#   bash scripts/serve_nvidia_x86.sh
#   VLX_DEVICE=cuda:1 VLX_PORT=8000 bash scripts/serve_nvidia_x86.sh
#
# Environment:
#   VLX_MODEL      local package dir or Hugging Face id (default: resources/VLX-Decide-1.0-2B,
#                  fallback: om-ai-lab/VLX-Decide-1.0-2B when the local package is missing)
#   VLX_DEVICE     cuda:0, cuda:1, ... (default: cuda:0)
#   VLX_BATCH_SIZE questions per forward pass (default: 1)
#   VLX_VERIFY     size (default, checks sizes + pointer hash) or full
#   VLX_HOST       bind address (default: 0.0.0.0 so the port can be published)
#   VLX_PORT       bind port (default: 8000)
#   VLX_NAME       model label returned in responses
#   VLX_ATTN_IMPL  flash_attention_2 (default) or sdpa
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODEL="${VLX_MODEL:-${ROOT}/resources/VLX-Decide-1.0-2B}"

exec python "${ROOT}/vlx_decide_server.py" \
    --model "${MODEL}" \
    --name "${VLX_NAME:-VLX-Decide-1.0-2B}" \
    --device "${VLX_DEVICE:-cuda:0}" \
    --batch-size "${VLX_BATCH_SIZE:-1}" \
    --verify "${VLX_VERIFY:-size}" \
    --host "${VLX_HOST:-0.0.0.0}" \
    --port "${VLX_PORT:-8000}" \
    "$@"
