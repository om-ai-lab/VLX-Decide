# VLX-Decide inference in Docker on NVIDIA x86

English | [中文](inference_zh.md) · [Project README](../../README.md) · [Inference guide](../inference.md)

This page covers the NVIDIA x86_64 Docker image: driver requirements, build, serving, and one-shot verification. For local installation, the Python API, and the HTTP request format, see the [inference guide](../inference.md).

[docker/Dockerfile.nvidia_x86](../../docker/Dockerfile.nvidia_x86) packages the runtime together with `flash-linear-attention` and the prebuilt `causal-conv1d` wheel, so the host only needs Docker, the NVIDIA driver, and NVIDIA Container Toolkit. The container serves the same HTTP API as `vlx_decide_server.py`.

## Driver requirements

The image is built on `nvcr.io/nvidia/pytorch:26.08-py3` (Ubuntu 24.04, Python 3.12, PyTorch 2.14, CUDA 13.4). That CUDA runtime needs an NVIDIA driver of **580 or later** on Linux x86_64; it was verified on driver 620.70.10. The container ships its own CUDA runtime, so the host needs no CUDA toolkit.

Memory: the 2B package is about 4.4 GB in BF16 and fits a single 8–16 GB GPU. The 27B package used about 51 GB in the reference environment and needs a 64–80 GB GPU; this repository has no tensor-parallel path, so a 40 GB A100 cannot hold it.

Run the host preflight from the repository root before building:

```bash
bash scripts/check_nvidia_x86.sh
```

## Prepare the image

Clone the repository if needed and run all host-side commands from its root. Choose one of the following.

- Build from [docker/Dockerfile.nvidia_x86](../../docker/Dockerfile.nvidia_x86):

  ```bash
  docker build -f docker/Dockerfile.nvidia_x86 -t vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 .
  ```

  The build context is the repository root. `.dockerignore` keeps `resources/` (weights) and development files out of the image, so weights are mounted at run time. To use another package index during the build:

  ```bash
  docker build -f docker/Dockerfile.nvidia_x86 \
    --build-arg PIP_INDEX_URL=https://pypi.org/simple \
    -t vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 .
  ```

- Pull the prebuilt image:

  ```bash
  docker pull registry.linker.cc/vlx/vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
  ```

  The commands below use the short local tag. Tag the pulled image once so they work unchanged, or replace the image name in each command:

  ```bash
  docker tag registry.linker.cc/vlx/vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 \
    vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
  ```

## Start the server

```bash
docker run -d --name decide-dev \
  --gpus device=0 \
  --shm-size=16g \
  -p 8000:8000 \
  -v "$PWD:/workspace" \
  -w /workspace \
  vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
```

`--gpus device=0` selects host GPU 0; change the index to use the other card. The bind mount supplies `resources/` and makes request media and saved results visible on the host. The image's default command runs `scripts/serve_nvidia_x86.sh`, which serves `resources/VLX-Decide-1.0-2B` on `0.0.0.0:8000` and honours `VLX_MODEL`, `VLX_DEVICE`, `VLX_BATCH_SIZE`, `VLX_VERIFY`, and `VLX_PORT` from `docker run -e`.

Wait for the model to load, then check it:

```bash
docker logs -f decide-dev          # ends with "Listening on http://0.0.0.0:8000"
curl http://127.0.0.1:8000/health
```

```json
{"status": "ready", "model": "VLX-Decide-1.0-2B", "arch": "pointer", "pointer_pool": "last"}
```

Send a decision:

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"route":{"type":"choice","instructions":"Choose the support queue.","criteria":{"billing":"Billing","technical":"Technical support"}}}}'
```

The response wraps the result under `answers` and adds `model` and `usage.latency_ms`. HTTP `images` and `videos` must be base64 data URLs; the server does not open host paths or URLs. [HTTP examples in the 2B model card](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#serve-locally-http-api)

## Run one-shot checks inside the container

Use an interactive container to run the Python API and the helper scripts:

```bash
docker run -d --name decide-dev --gpus device=0 --shm-size=16g \
  -v "$PWD:/workspace" -w /workspace --entrypoint sleep \
  vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 infinity
docker exec -it decide-dev bash
```

From `/workspace`:

```bash
bash scripts/run_nvidia_x86.sh                       # text choice + noul smoke test
bash scripts/run_nvidia_x86.sh --image path/to.png   # adds a marks-rendered image question
bash scripts/serve_nvidia_x86.sh                     # start the HTTP server in this shell
```

`scripts/serve_nvidia_x86.sh` reads `VLX_MODEL`, `VLX_DEVICE`, `VLX_BATCH_SIZE`, `VLX_VERIFY`, `VLX_HOST`, and `VLX_PORT` from the environment, so `VLX_DEVICE=cuda:1 bash scripts/serve_nvidia_x86.sh` serves from the second GPU. `scripts/run_nvidia_x86.sh` reads `VLX_MODEL`, `VLX_DEVICE`, and `VLX_VERIFY`.

The image contains no weights. Either mount a directory holding `resources/VLX-Decide-1.0-2B/`, or set `VLX_MODEL=om-ai-lab/VLX-Decide-1.0-2B` to download from Hugging Face on first start and persist the cache with `-v "$HOME/.cache/huggingface:/workspace/.cache/huggingface"`.

## Verify the accelerated path

`flash-linear-attention` and `causal-conv1d` are installed, so the Gated DeltaNet layers use the fast kernels instead of the PyTorch fallback:

```bash
python -c "import fla, causal_conv1d; print(fla.__version__)"
```

Triton compiles the FLA kernels on the first forward pass; the base image already ships the C compiler and Python headers this needs. The first request of a fresh container therefore includes kernel compilation: on one A100-PCIE-40GB, a text-only `choice` request took about 50 s the first time and about 60 ms on the next request.

When a kernel is missing, Transformers prints `The fast path is not available because one of the required library is not installed` (or `causal_conv1d_fn is falling back to its reference PyTorch implementation`) before the model is built; inference still works, just slower.
