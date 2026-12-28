#!/usr/bin/env bash
# Host preflight for docker/Dockerfile.nvidia_x86.
#
# Checks the NVIDIA driver / CUDA level the image needs, the NVIDIA container
# runtime, GPU visibility for Docker, and disk space for the image and weights.
#
#   bash scripts/check_nvidia_x86.sh
set -uo pipefail

status=0
ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
fail() { printf '  [fail] %s\n' "$*"; status=1; }

echo "NVIDIA x86_64 Docker preflight"

# 1. Docker and the NVIDIA container runtime.
if command -v docker >/dev/null 2>&1; then
    ok "docker: $(docker --version 2>/dev/null | cut -d, -f1)"
else
    fail "docker not found"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)"
    if [[ -n "${driver}" ]]; then
        major="${driver%%.*}"
        if [[ "${major}" -ge 580 ]]; then
            ok "NVIDIA driver ${driver} supports CUDA 13"
        else
            fail "NVIDIA driver ${driver} is too old: the image needs CUDA 13 support (driver >= 580)"
        fi
    else
        fail "nvidia-smi could not report a driver version"
    fi
    ok "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' -)"
else
    fail "nvidia-smi not found (install the NVIDIA driver)"
fi

if command -v docker >/dev/null 2>&1; then
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
        ok "docker has the nvidia runtime"
    else
        fail "docker has no nvidia runtime (install NVIDIA Container Toolkit)"
    fi
    if docker run --rm --gpus all ubuntu:24.04 \
            nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        ok "containers can see the GPUs"
    else
        warn "could not start a GPU container (image not pulled yet, or GPU access is misconfigured)"
    fi
fi

# 2. Disk space: image ~28 GB, 2B weights ~4.5 GB.
avail_gb="$(df -Pk . 2>/dev/null | awk 'NR==2 {printf "%d", $4/1024/1024}')"
if [[ -n "${avail_gb}" ]]; then
    if [[ "${avail_gb}" -ge 40 ]]; then
        ok "free disk: ${avail_gb} GB"
    else
        warn "free disk: ${avail_gb} GB (image + weights need about 40 GB)"
    fi
fi

# 3. Model weights (mounted into the container, not baked into the image).
if [[ -f resources/VLX-Decide-1.0-2B/MODEL_MANIFEST.json ]]; then
    ok "2B model package present at resources/VLX-Decide-1.0-2B"
elif [[ -f resources/VLX-Decide-1.0-27B/MODEL_MANIFEST.json ]]; then
    ok "27B model package present at resources/VLX-Decide-1.0-27B"
else
    warn "no local model package; download one with: hf download om-ai-lab/VLX-Decide-1.0-2B --local-dir resources/VLX-Decide-1.0-2B"
fi

if [[ "${status}" -eq 0 ]]; then
    echo "Preflight passed."
else
    echo "Preflight failed: fix the [fail] items above." >&2
fi
exit "${status}"
