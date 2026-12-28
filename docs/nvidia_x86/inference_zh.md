# VLX-Decide NVIDIA x86（如 A100）Docker 推理

[English](inference.md) · 中文 · [项目主页](../../README_zh.md) · [推理指南](../inference_zh.md)

本文介绍 NVIDIA x86_64 Docker 镜像：驱动要求、构建、服务启动与一次性验证。本地安装、Python API 与 HTTP 请求格式见[推理指南](../inference_zh.md)。

[docker/Dockerfile.nvidia_x86](../../docker/Dockerfile.nvidia_x86) 已打包推理依赖、`flash-linear-attention` 以及预编译的 `causal-conv1d` wheel，宿主机只需安装 Docker、NVIDIA 驱动和 NVIDIA Container Toolkit。容器对外提供与 `vlx_decide_server.py` 相同的 HTTP 接口。

## 驱动要求

镜像基于 `nvcr.io/nvidia/pytorch:26.08-py3`（Ubuntu 24.04、Python 3.12、PyTorch 2.14、CUDA 13.4）。该 CUDA 运行时要求宿主机驱动为 Linux x86_64 上 **580 及以上**，已在 620.70.10 上验证。容器自带 CUDA 运行时，宿主机无需安装 CUDA 工具链。

显存方面：2B 模型包 BF16 约 4.4 GB，单张 8–16 GB 显卡即可。27B 模型包在参考环境加载后占用约 51 GB，需要 64–80 GB 显存；本仓库没有张量并行实现，因此 40 GB 的 A100 无法承载 27B。

在仓库根目录先运行宿主机预检：

```bash
bash scripts/check_nvidia_x86.sh
```

## 准备镜像

如尚未克隆仓库，请先克隆，并在仓库根目录执行以下宿主机命令。任选一种方式。

- 使用 [docker/Dockerfile.nvidia_x86](../../docker/Dockerfile.nvidia_x86) 构建：

  ```bash
  docker build -f docker/Dockerfile.nvidia_x86 -t vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 .
  ```

  构建上下文为仓库根目录。`.dockerignore` 会把 `resources/`（模型权重）和开发文件排除在镜像之外，权重在运行时挂载。如需在构建时使用其他软件源：

  ```bash
  docker build -f docker/Dockerfile.nvidia_x86 \
    --build-arg PIP_INDEX_URL=https://pypi.org/simple \
    -t vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 .
  ```

- 拉取预构建镜像：

  ```bash
  docker pull registry.linker.cc/vlx/vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
  ```

  下文的命令使用短标签。把拉取的镜像打一次 tag 即可直接复用这些命令，或在每条命令中替换镜像名：

  ```bash
  docker tag registry.linker.cc/vlx/vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 \
    vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
  ```

## 启动服务

```bash
docker run -d --name decide-dev \
  --gpus device=0 \
  --shm-size=16g \
  -p 8000:8000 \
  -v "$PWD:/workspace" \
  -w /workspace \
  vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64
```

`--gpus device=0` 选择 0 号显卡，可改为 1 使用另一张卡。仓库挂载到 `/workspace`，提供 `resources/`，并使请求素材与结果文件在宿主机可见。镜像默认命令运行 `scripts/serve_nvidia_x86.sh`，在 `0.0.0.0:8000` 上服务 `resources/VLX-Decide-1.0-2B`，并接受 `docker run -e` 传入的 `VLX_MODEL`、`VLX_DEVICE`、`VLX_BATCH_SIZE`、`VLX_VERIFY`、`VLX_PORT`。

等待模型加载完成后检查状态：

```bash
docker logs -f decide-dev          # 最后一行是 "Listening on http://0.0.0.0:8000"
curl http://127.0.0.1:8000/health
```

```json
{"status": "ready", "model": "VLX-Decide-1.0-2B", "arch": "pointer", "pointer_pool": "last"}
```

发送一次决策请求：

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"route":{"type":"choice","instructions":"Choose the support queue.","criteria":{"billing":"Billing","technical":"Technical support"}}}}'
```

HTTP 请求中的 `images` 和 `videos` 必须使用 base64 data URL，服务端不会读取宿主机路径或 URL。[2B 模型卡中的 HTTP 示例](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#serve-locally-http-api)

## 在容器内运行一次性检查

需要交互式使用 Python API 和辅助脚本时：

```bash
docker run -d --name decide-dev --gpus device=0 --shm-size=16g \
  -v "$PWD:/workspace" -w /workspace --entrypoint sleep \
  vlx-decide:py3.12-ubuntu24.04-nvidia-x86_64 infinity
docker exec -it decide-dev bash
```

在 `/workspace` 下执行：

```bash
bash scripts/run_nvidia_x86.sh                       # 文本 choice + noul 冒烟测试
bash scripts/run_nvidia_x86.sh --image path/to.png   # 追加一个 marks 渲染的图像题
bash scripts/serve_nvidia_x86.sh                     # 在当前终端启动 HTTP 服务
```

`scripts/serve_nvidia_x86.sh` 从环境变量读取 `VLX_MODEL`、`VLX_DEVICE`、`VLX_BATCH_SIZE`、`VLX_VERIFY`、`VLX_HOST` 和 `VLX_PORT`，例如 `VLX_DEVICE=cuda:1 bash scripts/serve_nvidia_x86.sh` 使用第二张显卡。`scripts/run_nvidia_x86.sh` 读取 `VLX_MODEL`、`VLX_DEVICE` 和 `VLX_VERIFY`。

镜像不包含模型权重。请挂载包含 `resources/VLX-Decide-1.0-2B/` 的目录；或设置 `VLX_MODEL=om-ai-lab/VLX-Decide-1.0-2B` 在首次启动时从 Hugging Face 下载，并用 `-v "$HOME/.cache/huggingface:/workspace/.cache/huggingface"` 持久化缓存。

## 确认加速路径

镜像已安装 `flash-linear-attention` 和 `causal-conv1d`，Gated DeltaNet 层会使用加速内核而非 PyTorch 回退实现：

```bash
python -c "import fla, causal_conv1d; print(fla.__version__)"
```

FLA 内核在首次前向时由 Triton 编译，基础镜像已自带所需的 C 编译器与 Python 头文件。新容器的首次请求会包含内核编译时间：在单张 A100-PCIE-40GB 上，纯文本 `choice` 请求首次约 50 秒，之后约 60 毫秒。

缺少内核时，Transformers 会在构建模型前打印 `The fast path is not available because one of the required library is not installed`（或 `causal_conv1d_fn is falling back to its reference PyTorch implementation`）；推理仍可运行，只是更慢。
