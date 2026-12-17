
"""Build the Qwen3.5-backed decision model and trainable heads."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .compat.core_format import FORMAT_ID, MAX_OPTIONS, answer_codes
from .compat.core_runtime import linearize_patch_embed

DECISION_CONFIG = "decision_config.json"
SMALL_FILES = [
    "*.json",
    "*.jinja",
    "*.txt",
    "*.py",
    "LICENSE",
    "NOTICE",
]


@dataclass
class Source:
    """A resolved starting checkpoint."""

    path: Path
    is_package: bool
    repo_id: str
    revision: str | None
    decision: dict[str, Any] | None


def resolve_source(name_or_path: str, revision: str | None = None, weights: bool = True) -> Source:
    """A local directory or a Hub snapshot; ``weights=False`` fetches only configs, tokenizer and code."""
    local = Path(os.fspath(name_or_path)).expanduser()
    if local.is_dir():
        path, repo_id, commit = local, str(name_or_path), revision
    else:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                name_or_path,
                revision=revision,
                allow_patterns=None if weights else SMALL_FILES,
            )
        )
        repo_id = name_or_path
        commit = path.name if len(path.name) == 40 else revision
    decision = None
    if (path / DECISION_CONFIG).is_file():
        decision = json.loads((path / DECISION_CONFIG).read_text(encoding="utf-8"))
    return Source(path, decision is not None, repo_id, commit, decision)


def base_of(source: Source) -> tuple[str, str | None]:
    """The original base model (repo id, revision) of a source, following packages back to their base."""
    if source.is_package:
        return source.decision.get("base_model", source.repo_id), source.decision.get("revision")
    return source.repo_id, source.revision


DEFAULT_ATTENTION_IMPLEMENTATION = "flash_attention_2"
ATTENTION_IMPLEMENTATIONS = (DEFAULT_ATTENTION_IMPLEMENTATION, "sdpa")


def resolve_attention_implementation(name: str | None = None) -> str:
    """Choose the attention backend for the language and vision towers.

    An explicit argument overrides ``VLX_ATTN_IMPL``, which overrides the FlashAttention-2 default.
    """
    implementation = (name or os.environ.get("VLX_ATTN_IMPL") or DEFAULT_ATTENTION_IMPLEMENTATION).strip()
    if implementation not in ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"unknown attention implementation {implementation!r} "
            f"(one of {', '.join(ATTENTION_IMPLEMENTATIONS)})"
        )
    if implementation == "flash_attention_2":
        import flash_attn  # noqa: F401  fail early when the package is missing
    return implementation


def enable_noncausal_full_attention(text_model: nn.Module, attn_implementation: str | None = None) -> None:
    """Softmax-attention layers see the whole prompt; Gated DeltaNet layers keep their causal scan.

    Same masks as the shared runtime (``core_runtime.enable_noncausal_full_attention``): a boolean key
    mask (padding excluded) for full attention and transformers' recurrent padding mask for the
    linear-attention layers. SDPA takes the key mask as ``[B, 1, 1, L]``; FlashAttention-2 takes the
    same padding information as a 2D ``[B, L]`` mask and reads causality from the module, so every
    full-attention layer is marked non-causal here. Unlike the runtime hook it allows autograd (it
    never needs the embeddings: the multimodal backbone always passes ``inputs_embeds``).
    """
    from transformers.masking_utils import create_recurrent_attention_mask

    implementation = attn_implementation or text_model.config._attn_implementation
    if implementation not in ATTENTION_IMPLEMENTATIONS:
        raise ValueError(f"noncausal full attention does not support {implementation!r}")

    # FlashAttention reads is_causal from the module; SDPA already becomes non-causal whenever a mask
    # is supplied, but marking the modules keeps both backends on the same contract.
    for layer in text_model.layers:
        if getattr(layer, "block_type", None) == "full_attention":
            layer.self_attn.is_causal = False

    def mask_inputs(module, args, kwargs):
        if args:
            raise ValueError("noncausal full attention requires keyword inputs")
        if kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("noncausal classification does not use a KV cache")
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs["input_ids"])
            kwargs["inputs_embeds"], kwargs["input_ids"] = embeddings, None
        padding = kwargs.get("attention_mask")
        if padding is None:
            padding = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        if isinstance(padding, dict):  # already converted (e.g. re-entrant checkpointing)
            return args, kwargs
        full_mask = padding.bool() if implementation == "flash_attention_2" else padding[:, None, None, :].bool()
        kwargs["attention_mask"] = {
            "full_attention": full_mask,
            "linear_attention": create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=padding
            ),
        }
        return args, kwargs

    text_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


class Readout(nn.Module):
    """``[255, hidden]`` FP32 code readout: logits = last hidden state (as FP32) @ weight.T."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float().clone())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float() @ self.weight.float().T


ARCHS = ("code-readout", "pointer")
POINTER_POOLS = ("mean", "last", "marker")
# One existing special token, so it never merges with the option text and the embedding table stays put.
POINTER_MARKER = "<|object_ref_end|>"
POINTER_FILE = "pointer.safetensors"  # pointer-readout weights in a package (``decision_config.json`` "arch": "pointer")


class PointerReadout(nn.Module):
    """Option-pointer readout (``--arch pointer``): each option is also scored from its own tokens.

    e_j is a vector of option j (``option_index`` == j): the mean of those hidden states (``mean``), or the
    last of them (``last``, and ``marker`` — the data pipeline marks only the marker token). Then
    s_j = gate * <W_q h_last, W_k e_j> / sqrt(dim), added to the code logit of option j. The gate starts at 0,
    so at step 0 a ``mean`` or ``last`` model equals the code readout alone (code-readout); rows without option spans
    get 0. ``marker`` changes the prompt, so its backbone states differ from code-readout even while the gate is 0.
    """

    def __init__(self, hidden: int, dim: int = 256, pool: str = "mean"):
        super().__init__()
        if pool not in POINTER_POOLS:
            raise ValueError(f"unknown pointer pool {pool!r} (one of {', '.join(POINTER_POOLS)})")
        self.query = nn.Linear(hidden, dim, bias=False)
        self.key = nn.Linear(hidden, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))  # shape [1]: FSDP2 shards on dim 0
        self.dim = dim
        self.pool = pool

    def forward(self, last: torch.Tensor, hidden: torch.Tensor, option_index: torch.Tensor) -> torch.Tensor:
        width = max(1, int(option_index.max()) + 1)
        member = option_index[..., None] == torch.arange(width, device=hidden.device)  # [B, L, K]
        if self.pool == "mean":
            weights = member.float()
            sums = torch.einsum("blk,bld->bkd", weights, hidden.float())
            pooled = sums / weights.sum(1).clamp(min=1.0)[..., None]  # [B, K, d]
        else:
            pooled = _last_option_token(hidden, member)
        q = self.query(last.float())  # [B, dim]
        k = self.key(pooled)  # [B, K, dim]
        scores = torch.einsum("bd,bkd->bk", q, k) / self.dim ** 0.5
        out = torch.zeros(last.shape[0], MAX_OPTIONS, device=last.device, dtype=torch.float32)
        out[:, :width] = scores
        return self.gate * out


def _last_option_token(hidden: torch.Tensor, member: torch.Tensor) -> torch.Tensor:
    """Hidden state at the last token of each option. Options with no token get 0."""
    batch, length, dim = hidden.shape
    width = member.shape[-1]
    positions = torch.arange(length, device=hidden.device).view(1, length, 1)
    last_pos = torch.where(member, positions, -1).max(dim=1).values  # [B, K]
    valid = last_pos >= 0
    pooled = torch.zeros(batch, width, dim, device=hidden.device, dtype=torch.float32)
    rows, cols = valid.nonzero(as_tuple=True)
    pooled[rows, cols] = hidden.float()[rows, last_pos[rows, cols]]
    return pooled


class DecisionModel(nn.Module):
    """Backbone + readout. ``forward`` returns masked code logits ``[B, 255]`` (FP32).

    ``arch="code-readout"`` is the code-readout architecture. ``arch="pointer"`` adds ``PointerReadout`` to the code logits and
    needs ``option_index`` in the batch (``Collator(spans=True)``). ``pointer_pool`` is ``mean`` (average the
    option's tokens), ``last`` (its last token) or ``marker`` (the ``<|object_ref_end|>`` appended to it).
    """

    def __init__(self, backbone: nn.Module, readout: torch.Tensor, temperature: float = 1.0, arch: str = "code-readout",
                 pointer_pool: str = "mean", attn_implementation: str | None = None):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r} (one of {', '.join(ARCHS)})")
        self.backbone = backbone
        self.readout = Readout(readout)
        self.temperature = float(temperature)
        self.arch = arch
        if arch == "pointer":
            self.pointer = PointerReadout(readout.shape[1], pool=pointer_pool)
        enable_noncausal_full_attention(backbone.language_model, attn_implementation)

    @property
    def config(self):
        return self.backbone.config

    @property
    def uses_spans(self) -> bool:
        return self.arch == "pointer"

    @property
    def pointer_pool(self) -> str:
        return self.pointer.pool if self.arch == "pointer" else "mean"

    def forward(self, counts: torch.Tensor, option_index: torch.Tensor | None = None,
                **inputs: torch.Tensor) -> torch.Tensor:
        out = self.backbone(**inputs, use_cache=False)
        # Left padding: the last position is every row's last prompt token.
        last = out.last_hidden_state[:, -1]
        logits = self.readout(last)
        if self.arch == "pointer":
            if option_index is None:
                raise ValueError("arch 'pointer' needs option_index (Collator(spans=True))")
            logits = logits + self.pointer(last, out.last_hidden_state, option_index)
        logits = logits / self.temperature
        invalid = torch.arange(MAX_OPTIONS, device=logits.device)[None] >= counts[:, None]
        return logits.masked_fill(invalid, float("-inf"))


def package_arch(source: Source) -> str:
    """The architecture of a source: "pointer" for a package with a pointer readout, else "code-readout"."""
    return (source.decision or {}).get("arch", "code-readout")


def package_pointer_pool(source: Source) -> str:
    """How a package builds each option vector. Missing means ``mean`` (packages trained before the flag)."""
    pool = (source.decision or {}).get("pointer_pool", "mean")
    if pool not in POINTER_POOLS:
        raise ValueError(f"unknown pointer pool {pool!r} (one of {', '.join(POINTER_POOLS)})")
    return pool


def assert_pointer_marker(tokenizer) -> None:
    """The marker is one token and does not merge with the option text in front of it."""
    marker_id = tokenizer.convert_tokens_to_ids(POINTER_MARKER)
    unk = getattr(tokenizer, "unk_token_id", None)
    if not isinstance(marker_id, int) or marker_id < 0 or marker_id == unk:
        raise ValueError(f"{POINTER_MARKER} is not a single token of this tokenizer")
    text = f"A: paris.{POINTER_MARKER}\nB: 柏林{POINTER_MARKER}"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if ids.count(marker_id) != 2:
        raise ValueError(f"{POINTER_MARKER} does not stay a single token after option text")


def load_pointer(source: Source) -> dict[str, torch.Tensor] | None:
    """A package's pointer-readout weights (FP32), or None."""
    if package_arch(source) != "pointer":
        return None
    from safetensors.torch import load_file

    return {k: v.float() for k, v in load_file(str(source.path / POINTER_FILE)).items()}


def _lm_head_rows(path: Path, config: Any, token_ids: list[int]) -> torch.Tensor:
    """Rows ``token_ids`` of a base checkpoint's LM head (the input embedding when tied)."""
    from safetensors import safe_open

    text = getattr(config, "text_config", config)
    tied = bool(getattr(config, "tie_word_embeddings", False) or getattr(text, "tie_word_embeddings", False))
    wanted = (
        ["model.language_model.embed_tokens.weight", "language_model.embed_tokens.weight"]
        if tied
        else ["lm_head.weight"]
    )
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = {name: path / weight_map[name] for name in wanted if name in weight_map}
    else:
        files = {}
        for file in sorted(path.glob("*.safetensors")):
            with safe_open(str(file), framework="pt") as handle:
                files.update({name: file for name in wanted if name in handle.keys()})
    for name in wanted:
        if name in files:
            with safe_open(str(files[name]), framework="pt") as handle:
                rows = handle.get_slice(name)
                return torch.stack([rows[i : i + 1][0] for i in token_ids]).float()
    raise ValueError(f"{path} has none of {wanted}; cannot initialise the readout")


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
    tokenizer.padding_side = "left"
    return tokenizer


def check_codes(tokenizer, decision: dict[str, Any] | None) -> tuple[list[str], list[int]]:
    codes, token_ids = answer_codes(tokenizer)
    if decision is not None and (decision.get("codes") != codes or decision.get("token_ids") != token_ids):
        raise ValueError("the package's answer codes differ from its tokenizer's")
    return codes, token_ids


CHUNKED_SDPA = "sdpa_chunked"


def register_chunked_sdpa(chunk: int = 1024) -> str:
    """Register SDPA that runs the queries in chunks of ``chunk`` and return its attention implementation name.

    For non-causal attention (the vision tower) this is exact: every query still attends to all keys. GPUs
    without a memory-efficient bf16 kernel (Turing) fall back to the math path, which materialises the full
    score matrix: two 2.25 GB buffers per layer for a 1.6-megapixel image. Chunking caps them at chunk x keys.
    """
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        length = query.shape[-2]
        if length <= chunk:
            return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                          scaling=scaling, is_causal=is_causal, **kwargs)
        if is_causal or getattr(module, "is_causal", False):
            raise ValueError("chunked SDPA is only exact for non-causal attention")
        outputs = []
        for start in range(0, length, chunk):
            mask = attention_mask
            if mask is not None and mask.dim() >= 2 and mask.shape[-2] == length:
                mask = mask[..., start:start + chunk, :]
            out, _ = sdpa_attention_forward(module, query[..., start:start + chunk, :], key, value, mask,
                                            dropout=dropout, scaling=scaling, is_causal=False, **kwargs)
            outputs.append(out)  # [batch, chunk, heads, dim]
        return torch.cat(outputs, dim=1), None

    AttentionInterface.register(CHUNKED_SDPA, forward)
    return CHUNKED_SDPA


def load_backbone(source: Source, device: str | torch.device = "cpu", dtype=torch.bfloat16,
                  attn_implementation: str = DEFAULT_ATTENTION_IMPLEMENTATION):
    """The ``Qwen3_5Model`` of a base checkpoint or code-readout-format package."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    cfg_dict = json.loads((source.path / "config.json").read_text(encoding="utf-8"))
    kind = cfg_dict.get("model_type")
    if kind not in ("qwen3_5", "vlx_decide"):
        raise ValueError(f"expected a qwen3_5 or vlx_decide checkpoint, got model_type {kind!r}")
    backbone_config = Qwen3_5Config.from_dict({**cfg_dict, "model_type": "qwen3_5"})
    backbone = Qwen3_5Model.from_pretrained(
        str(source.path),
        config=backbone_config,
        dtype=dtype,
        attn_implementation=attn_implementation,
        device_map={"": str(device)},
    )
    # The runtime runs the vision patch embedding (a Conv3d with kernel == stride) as the equal linear
    # map; doing the same keeps image/video logits identical between training and inference.
    linearize_patch_embed(backbone)
    return backbone


def initial_readout(source: Source, backbone: nn.Module, token_ids: list[int]) -> torch.Tensor:
    if source.is_package:
        from safetensors.torch import load_file

        weight = load_file(str(source.path / "readout.safetensors"))["weight"].float()
    else:
        weight = _lm_head_rows(source.path, backbone.config, token_ids)
    hidden = backbone.config.text_config.hidden_size
    if tuple(weight.shape) != (MAX_OPTIONS, hidden):
        raise ValueError(f"readout has shape {tuple(weight.shape)}, expected {(MAX_OPTIONS, hidden)}")
    return weight


def build_model(source: Source, device: str | torch.device = "cpu", dtype=torch.bfloat16,
                attn_implementation: str | None = None):
    """(model, tokenizer, codes) from a base checkpoint or a code-readout-format package (with its pointer readout, if any)."""
    if source.is_package and source.decision.get("format_id") != FORMAT_ID:
        raise ValueError(f"unsupported package format {source.decision.get('format_id')!r}")
    implementation = resolve_attention_implementation(attn_implementation)
    tokenizer = load_tokenizer(source.path)
    codes, token_ids = check_codes(tokenizer, source.decision)
    backbone = load_backbone(source, device, dtype, implementation)
    readout = initial_readout(source, backbone, token_ids)
    temperature = float((source.decision or {}).get("temperature", 1.0))
    arch = package_arch(source)
    pool = package_pointer_pool(source) if arch == "pointer" else "mean"
    if pool == "marker":
        assert_pointer_marker(tokenizer)
    model = DecisionModel(backbone, readout.to(device), temperature, arch=arch, pointer_pool=pool,
                          attn_implementation=implementation)
    pointer = load_pointer(source)
    if pointer is not None:
        model.pointer.load_state_dict(pointer)
        model.pointer.to(device)
    return model, tokenizer, codes
