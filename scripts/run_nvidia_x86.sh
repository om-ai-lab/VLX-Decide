#!/usr/bin/env bash
# Run the one-shot VLX-Decide decision demo inside the NVIDIA x86_64 container.
#
#   bash scripts/run_nvidia_x86.sh
#   bash scripts/run_nvidia_x86.sh --image demo/image.jpg
#
# Environment:
#   VLX_MODEL   local package dir or Hugging Face id (default: resources/VLX-Decide-1.0-2B,
#               fallback: om-ai-lab/VLX-Decide-1.0-2B when the local package is missing)
#   VLX_DEVICE  cuda:0, cuda:1, ... (default: cuda:0)
#   VLX_VERIFY  size (default, checks sizes + pointer hash) or full
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODEL="${VLX_MODEL:-${ROOT}/resources/VLX-Decide-1.0-2B}"
if [[ ! -f "${MODEL}/MODEL_MANIFEST.json" ]]; then
    MODEL="${VLX_MODEL_ID:-om-ai-lab/VLX-Decide-1.0-2B}"
fi

exec python "${ROOT}/scripts/smoke_decision.py" \
    --model "${MODEL}" \
    --device "${VLX_DEVICE:-cuda:0}" \
    --batch-size "${VLX_BATCH_SIZE:-1}" \
    --verify "${VLX_VERIFY:-size}" \
    "$@"
