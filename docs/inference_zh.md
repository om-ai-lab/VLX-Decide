# VLX-Decide 推理指南

[English](inference.md) · 中文 · [项目主页](../README_zh.md)

## 环境要求与模型选择

示例使用 Python 3.12 和支持 CUDA 的 NVIDIA GPU。先选用与 CUDA 环境匹配的 PyTorch 和 torchvision，再安装仓库依赖。发布参考环境使用 PyTorch 2.10.0 和 torchvision 0.25.0。[依赖列表](../requirements.txt)

| 模型 | 显存参考 | 起始批大小 |
| --- | --- | ---: |
| VLX-Decide-1.0-2B | BF16 权重约 4.4 GB。模型卡推荐使用 8–16 GB 显存的 GPU。 | 1 |
| VLX-Decide-1.0-27B | 使用 80 GB 显存的 GPU。参考环境下模型加载后占用约 51 GB。 | 1 |

批大小按问题数计算。较大的图像或较长的视频会增加显存占用。已验证的软件版本见模型卡。[2B 模型卡](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B) · [27B 模型卡](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-27B)

```bash
git clone https://github.com/om-ai-lab/VLX-Decide.git
cd VLX-Decide
python -m pip install -r requirements.txt
```

### 注意力后端

语言与视觉塔默认使用 FlashAttention-2（`flash_attention_2`）。NVIDIA Docker 镜像已包含 `flash_attn`。缺少该依赖时，默认加载模型会报错。如需使用 PyTorch SDPA，可设置 `VLX_ATTN_IMPL=sdpa`，或给 `from_pretrained` 传入 `attn_implementation="sdpa"`。

在单张 A100-PCIE-40GB 上，512 token 的纯文本决策使用 FlashAttention-2 耗时约 59 ms，使用 SDPA 耗时约 66 ms（进程内 `decide()` 计时，8 次）。同一请求的概率最大差异为 0.006。

## 加载模型

在仓库根目录运行 Python。首次调用会将 Hugging Face 模型包下载到本地缓存。通过仓库 ID 选择 2B 或 27B。

```python
from vlx_decide_runtime import VLXDecide

model = VLXDecide.from_pretrained(
    "om-ai-lab/VLX-Decide-1.0-2B",
    device="cuda:0",
    batch_size=1,
)
```

也可以把完整的模型包下载到指定目录，再把目录传给 `from_pretrained`。

```bash
hf download om-ai-lab/VLX-Decide-1.0-27B --local-dir ../VLX-Decide-1.0-27B
```

```python
model = VLXDecide.from_pretrained(
    "../VLX-Decide-1.0-27B",
    device="cuda:0",
    batch_size=1,
    local_files_only=True,
)
```

默认的 `verify="full"` 按 `MODEL_MANIFEST.json` 验证模型包。重复加载已校验的模型包时，可用 `verify="size"` 检查清单内所有文件的大小，并继续对 `pointer.safetensors` 做 SHA-256 校验。

## Python 决策示例

请求包含 `questions`，可以按需附上 `state`、`images` 和 `videos`。结果按问题 ID 返回。`choice` 给出选中的候选 ID 和各选项的概率，`noul` 给出 `P(true)`，`score` 给出期望等级和各等级的概率。

```python
answers = model.decide({
    "state": "I was charged twice for the same order.",
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "Choose the best support queue.",
            "criteria": {"billing": "Billing", "technical": "Technical support"},
        },
    },
})
print(answers["route"]["probabilities"])
```

MADI 风格的图像题可以用结构化对象表示候选框、点或路径。下面使用 0–1000 坐标，并在图上标出每个候选框的 ID。

```python
answers = model.decide({
    "images": ["street_scene.jpg"],
    "coords": "norm1000",
    "questions": {
        "person": {
            "type": "choice",
            "render": "marks",
            "instructions": "Choose the box around the person holding an umbrella.",
            "criteria": {
                "left": {"region": {"image": 0, "bbox": [110, 220, 310, 790]}},
                "right": {"region": {"image": 0, "bbox": [664, 434, 980, 848]}},
            },
        },
    },
})
print(answers["person"]["choice"])
```

视频片段候选通过从 0 开始的下标引用视频，时间单位为秒。

```python
answers = model.decide({
    "videos": ["kitchen_clip.mp4"],
    "questions": {
        "moment": {
            "type": "choice",
            "instructions": "When does the person sit down?",
            "criteria": {
                "early": {"segment": {"video": 0, "start": 2.0, "end": 7.5}},
                "late": {"segment": {"video": 0, "start": 14.5, "end": 22.8}},
            },
        },
    },
})
print(answers["moment"]["probabilities"])
```

将示例中的文件路径替换为本地素材，并按实际画面调整候选项。点选、轨迹、视频帧和提问对象分别见模型卡中的 `point`、`trajectory`、`frame` 和 `subject`。[2B 请求格式](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#request--output-schema-text--multimodal) · [27B 请求格式](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-27B#request--output-schema-text--multimodal)

## 启动 HTTP 服务

从仓库根目录启动服务。用 `--name` 设置响应中显示的模型名。`--model` 也接受已下载的模型包目录。

```bash
python vlx_decide_server.py --model om-ai-lab/VLX-Decide-1.0-2B \
  --name VLX-Decide-1.0-2B --device cuda:0 --batch-size 1

curl http://127.0.0.1:8000/health
```

在另一个终端检查服务状态。服务就绪后发送请求。

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"route":{"type":"choice","instructions":"Choose the support queue.","criteria":{"billing":"Billing","technical":"Technical support"}}}}'
```

HTTP 响应将 Python 的返回结果放在 `answers` 字段中。请求顶层的 `images` 和 `videos` 需编码为 base64 data URL，整个请求体上限为 64 MiB。[2B 模型卡中的 HTTP 示例](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#serve-locally-http-api)

## 常见问题

- 显存不足时，先用批大小 1，并减少媒体数量或缩小媒体尺寸。使用 27B 时检查当前进程可用的显存。
- 如果校验报缺文件、大小不符或哈希不符，请把同一个 Hugging Face revision 的完整模型包下载到一个新目录。
