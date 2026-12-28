# VLX-Decide inference

English · [中文](inference_zh.md) · [Project README](../README.md)

## Environment and model selection

The examples use Python 3.12 and a CUDA-enabled NVIDIA GPU. Install PyTorch and torchvision builds that match your CUDA environment, then install the repository dependencies. The release reference uses PyTorch 2.10.0 and torchvision 0.25.0. [requirements.txt](../requirements.txt)

| Model | GPU guidance | Batch size to start with |
| --- | --- | ---: |
| VLX-Decide-1.0-2B | BF16 weights are about 4.4 GB. The model card recommends an 8–16 GB GPU. | 1 |
| VLX-Decide-1.0-27B | Use an 80 GB GPU. The loaded model used about 51 GB in the reference environment. | 1 |

Each batch contains questions, and larger images or longer videos can increase memory usage. See the model cards for the tested software settings. [2B model card](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B) · [27B model card](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-27B)

```bash
git clone https://github.com/om-ai-lab/VLX-Decide.git
cd VLX-Decide
python -m pip install -r requirements.txt
```

### Attention backend

The language and vision towers default to FlashAttention-2 (`flash_attention_2`). The NVIDIA Docker image includes `flash_attn`. Without it, model loading fails unless you explicitly select PyTorch SDPA with `VLX_ATTN_IMPL=sdpa` or pass `attn_implementation="sdpa"` to `from_pretrained`.

On one A100-PCIE-40GB, a 512-token text decision took about 59 ms with FlashAttention-2 and 66 ms with SDPA (in-process `decide()` timing, 8 runs). The maximum probability difference on the same request was 0.006.

## Load the model

Run Python from the repository root. The first call downloads the Hugging Face package to the local cache. Select either published model by its repository ID.

```python
from vlx_decide_runtime import VLXDecide

model = VLXDecide.from_pretrained(
    "om-ai-lab/VLX-Decide-1.0-2B",
    device="cuda:0",
    batch_size=1,
)
```

For a separate local copy, download the complete package and pass its directory to `from_pretrained`.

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

By default, `verify="full"` checks the package against `MODEL_MANIFEST.json`. On repeat loads of a verified package, `verify="size"` checks all recorded file sizes and still verifies the SHA-256 of `pointer.safetensors`.

## Make decisions in Python

Send a record with `questions` and any combination of `state`, `images`, and `videos`. The result maps question IDs to their answers. A `choice` answer includes the selected candidate ID and probabilities by candidate. A `noul` answer gives `P(true)`. A `score` answer gives the expected level and its probability distribution.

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

For a MADI-style image decision, supply candidate boxes, points, or paths as structured objects. In this example, the box coordinates are on a 0–1000 scale and each box is labeled with its candidate ID on the image.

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

Video segment candidates refer to a video by zero-based index. Times are in seconds.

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

Use your own image or video paths and adjust the candidates to match. The model cards document additional formats, including `point`, `trajectory`, `frame`, and `subject`. [2B request schema](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#request--output-schema-text--multimodal) · [27B request schema](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-27B#request--output-schema-text--multimodal)

## Serve over HTTP

Start the server from the repository root. Set `--name` to the chosen model ID suffix for the response label. `--model` also accepts a local package directory.

```bash
python vlx_decide_server.py --model om-ai-lab/VLX-Decide-1.0-2B \
  --name VLX-Decide-1.0-2B --device cuda:0 --batch-size 1

curl http://127.0.0.1:8000/health
```

Run the health check in a second terminal. Once the server is ready, send a request.

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"route":{"type":"choice","instructions":"Choose the support queue.","criteria":{"billing":"Billing","technical":"Technical support"}}}}'
```

The response wraps the Python result under `answers`. Encode top-level HTTP `images` and `videos` as base64 data URLs. The server accepts request bodies up to 64 MiB. [HTTP examples in the 2B model card](https://huggingface.co/om-ai-lab/VLX-Decide-1.0-2B#serve-locally-http-api)

## Troubleshooting

- If CUDA runs out of memory, start with batch size 1 and reduce the number or size of media inputs. For 27B, check the GPU memory available to the process.
- If verification reports a missing file, size mismatch, or hash mismatch, download the complete package again into a fresh directory. Use files from the same Hugging Face revision.
