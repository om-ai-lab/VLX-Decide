
"""Training data: JSONL decision records, one example per question, batched by padded tokens.

One record per line, the System One request plus its answers:

    {"id": "optional",
     "state": "text or any JSON value",
     "images": ["path, http(s) URL or data URL", ...],          # optional
     "videos": ["path, http(s) URL or data URL", ...],          # optional
     "questions": {"route": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "b": null}},
                   "urgent": {"type": "noul", "instructions": "..."},
                   "level": {"type": "score", "instructions": "...", "criteria": ["low", "mid", "high"]}},
     "answers": {"route": "a", "urgent": true, "level": 2},
     "weight": 1.0}                                                # optional per-record loss weight

Options may also be grounded in the media (regions, frames, segments, trajectories, their own images or
clips) and a question may have a grounded ``subject``; see ``vlx_decide/multimodal.py``. Such questions are
lowered per example (``"render"``: text / marks / media) before prompting.

Every answered question becomes one training example (one forward pass), exactly as inference runs one
pass per question. Unanswered questions are skipped. See ``contract.target_distribution`` for the
accepted answer forms (hard labels, soft distributions, P(true), expected score levels).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .compat.core_format import MAX_OPTIONS
from .compat.core_runtime import (
    VIDEO_MAX_PIXELS,
    VIDEO_MAX_TOKENS,
    configure_video_processor,
    load_image,
    load_processor,
    load_video,
    visual_tokens,
)

from .contract import normalize_question, permute_choice, prompt_text, target_distribution
from .model import POINTER_MARKER, POINTER_POOLS
from .multimodal import inline_prompt, is_multimodal, lower, ordered_media

log = logging.getLogger(__name__)
INDEX_VERSION = 3
_PLANNER: "DecisionDataset | None" = None  # the dataset whose index forked workers plan (see _plan_lines)


def _plan_lines(chunk: list[tuple[int, int, bytes]]) -> tuple[list[tuple[int, int, str, str, int]], Counter]:
    """Worker side of a parallel index build: plan the questions of a chunk of (file, offset, line)."""
    rows: list[tuple[int, int, str, str, int]] = []
    skipped: Counter = Counter()
    for file_number, offset, line in chunk:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped["invalid JSON line"] += 1
            continue
        for key, text, extra in _PLANNER._plan_record(record, skipped):
            rows.append((file_number, offset, key, text, extra))
    return rows, skipped
# Planned tokens of one video when indexing (the runtime caps all videos of a request at 16,384).
VIDEO_TOKENS_ESTIMATE = 4096


def load_media_processor(path: Path):
    """The checkpoint's processor configured exactly as the runtime configures it (1.6 MP images, video)."""
    processor = load_processor(path)
    if getattr(processor, "video_processor", None) is not None:
        configure_video_processor(processor)
    return processor


@dataclass
class Entry:
    file: int
    offset: int
    question: str
    tokens: int


def _image_size(value: Any) -> tuple[int, int]:
    if isinstance(value, str) and not value.startswith(("data:", "http://", "https://")):
        from PIL import Image

        with Image.open(Path(value).expanduser()) as image:
            return image.size
    return load_image(value).size


def _video_tokens(processor, video) -> int:
    """Prompt tokens of a decoded video: frame pairs x tokens per (capped) frame, plus timestamps."""
    vp = processor.video_processor
    pixels = min(video.size[0] * video.size[1], VIDEO_MAX_PIXELS)
    per_frame = max(1, pixels // (vp.patch_size * vp.merge_size) ** 2)
    pairs = math.ceil(len(video.indices) / vp.temporal_patch_size)
    return min(pairs * (per_frame + 8), VIDEO_MAX_TOKENS)


class DecisionDataset(torch.utils.data.Dataset):
    """Examples of one or more JSONL files. ``tokens`` of each entry is its planned prompt length."""

    def __init__(
        self,
        files: list[str],
        tokenizer,
        processor,
        codes: list[str],
        *,
        max_tokens: int | None = None,
        shuffle_options: float = 0.0,
        seed: int = 0,
        cache_dir: str | None = None,
        media_root: str | None = None,
        index_workers: int = 0,
        pointer_pool: str = "mean",
    ):
        if pointer_pool not in POINTER_POOLS:
            raise ValueError(f"unknown pointer pool {pointer_pool!r} (one of {', '.join(POINTER_POOLS)})")
        self.files = [str(Path(f).expanduser()) for f in files]
        self.tokenizer = tokenizer
        self.processor = processor
        self.codes = codes
        self.pointer_pool = pointer_pool
        self.max_tokens = max_tokens
        self.shuffle_options = float(shuffle_options)
        self.seed = seed
        self.epoch = 0
        self.media_root = Path(media_root).expanduser() if media_root else None
        # planning a grounded question loads its media and lowers it: build the index of multimodal data
        # with this many forked processes (0: up to 16, 1: in this process)
        self.index_workers = index_workers or min(16, os.cpu_count() or 1)
        self.entries = self._load_index(cache_dir)

    # ------------------------------------------------------------------ index

    def _index_key(self) -> str:
        digest = hashlib.sha256()
        digest.update(f"v{INDEX_VERSION}|{self.max_tokens}|{self.pointer_pool}|{self.media_root}|".encode())
        digest.update(self.tokenizer.name_or_path.encode())
        for file in self.files:
            stat = Path(file).stat()
            digest.update(f"|{Path(file).resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode())
        return digest.hexdigest()[:24]

    def _load_index(self, cache_dir: str | None) -> list[Entry]:
        cache = Path(cache_dir) / f"index-{self._index_key()}.json" if cache_dir else None
        if cache is not None and cache.is_file():
            rows = json.loads(cache.read_text())
            return [Entry(*row) for row in rows]
        entries, skipped = self._build_index()
        for reason, count in skipped.most_common():
            log.warning("skipped %d questions: %s", count, reason)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps([[e.file, e.offset, e.question, e.tokens] for e in entries]))
            tmp.replace(cache)
        return entries

    def _build_index(self) -> tuple[list[Entry], Counter]:
        entries: list[Entry] = []
        skipped: Counter = Counter()
        pending: list[tuple[int, int, str, str, int]] = []

        def flush():
            if not pending:
                return
            ids = self.tokenizer([p[3] for p in pending], add_special_tokens=False)["input_ids"]
            for (file, offset, key, text, extra), sequence in zip(pending, ids):
                tokens = len(sequence) + extra
                if self.max_tokens and tokens > self.max_tokens:
                    skipped[f"over max_tokens={self.max_tokens}"] += 1
                    continue
                entries.append(Entry(file, offset, key, tokens))
            pending.clear()

        def lines():
            for file_number, file in enumerate(self.files):
                with open(file, "rb") as stream:
                    while True:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        if line.strip():
                            yield file_number, offset, line

        if self.processor is None or self.index_workers <= 1:
            for file_number, offset, line in lines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped["invalid JSON line"] += 1
                    continue
                for key, text, extra in self._plan_record(record, skipped):
                    pending.append((file_number, offset, key, text, extra))
                if len(pending) >= 2048:
                    flush()
            flush()
            return entries, skipped

        def chunks(size: int = 32):
            chunk = []
            for item in lines():
                chunk.append(item)
                if len(chunk) == size:
                    yield chunk
                    chunk = []
            if chunk:
                yield chunk

        global _PLANNER
        _PLANNER = self
        done = 0
        with multiprocessing.get_context("fork").Pool(self.index_workers) as pool:
            for rows, counts in pool.imap(_plan_lines, chunks(), chunksize=1):
                pending.extend(rows)
                skipped.update(counts)
                done += 1
                if len(pending) >= 2048:
                    flush()
                if done % 500 == 0:
                    log.info("indexing: %d records planned, %d questions", done * 32, len(entries) + len(pending))
        _PLANNER = None
        flush()
        return entries, skipped

    def _plan_record(self, record: dict[str, Any], skipped: Counter):
        """(question id, prompt text, media tokens not in the text) of each trainable question."""
        questions = record.get("questions") or {}
        answers = record.get("answers") or {}
        images = self._media(record.get("images"))
        videos = self._media(record.get("videos"))
        if (images or videos) and self.processor is None:
            skipped["record has images/videos but the checkpoint has no vision processor"] += len(answers)
            return
        extra = 0
        try:
            for image in images:
                extra += visual_tokens(self.processor.image_processor, *_image_size(image)) - 1
        except Exception as exc:  # noqa: BLE001 - one bad image skips its record
            skipped[f"unreadable image ({type(exc).__name__})"] += len(answers)
            return
        extra += min(VIDEO_TOKENS_ESTIMATE * len(videos), VIDEO_MAX_TOKENS)
        loaded = None
        for key, question in questions.items():
            if key not in answers:
                continue
            if is_multimodal(question):
                try:
                    if loaded is None:
                        loaded = ([load_image(v) for v in images], [load_video(v) for v in videos])
                    yield key, *self._plan_multimodal(record, key, loaded)
                except Exception as exc:  # noqa: BLE001 - one bad grounded question is skipped
                    skipped[f"invalid multimodal question ({type(exc).__name__}: {exc})"[:160]] += 1
                continue
            try:
                normalized = normalize_question(question)
                target_distribution(normalized, answers[key])
                text = pointer_prompt(
                    prompt_text(
                        self.processor if (images or videos) else self.tokenizer,
                        record.get("state"),
                        normalized.rendered,
                        self.codes,
                        len(images),
                        len(videos),
                    ),
                    self.codes,
                    len(normalized.keys),
                    self.pointer_pool,
                )
            except ValueError as exc:
                skipped[f"invalid question or answer ({exc})"] += 1
                continue
            yield key, text, extra

    def _plan_multimodal(self, record, key, loaded) -> tuple[str, int]:
        example = make_example(record, key, self.tokenizer, self.processor, self.codes, media=self._media,
                               loaded=loaded, pointer_pool=self.pointer_pool)
        extra = sum(visual_tokens(self.processor.image_processor, *image.size) - 1 for image in example["images"])
        extra += sum(_video_tokens(self.processor, video) for video in example["videos"])
        return example["text"], extra

    def _media(self, values: Any) -> list[Any]:
        if not values:
            return []
        if self.media_root is None:
            return list(values)
        return [
            str(self.media_root / v)
            if isinstance(v, str) and not v.startswith(("/", "data:", "http://", "https://", "~"))
            else v
            for v in values
        ]

    # ------------------------------------------------------------------ examples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.entries)

    def record(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        with open(self.files[entry.file], "rb") as stream:
            stream.seek(entry.offset)
            return json.loads(stream.readline())

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        record = self.record(index)
        rng = random.Random(f"{self.seed}|{self.epoch}|{index}")
        shuffle = self.shuffle_options > 0 and rng.random() < self.shuffle_options
        return make_example(record, entry.question, self.tokenizer, self.processor, self.codes,
                            media=self._media, rng=rng if shuffle else None, pointer_pool=self.pointer_pool)


def option_spans(text: str, codes: list[str], n: int, pool: str = "mean") -> list[tuple[int, int]] | None:
    """Character span of each option in a rendered prompt, or None.

    ``mean`` and ``last`` span the option text (after ``CODE: ``). ``marker`` spans only the
    ``POINTER_MARKER`` appended to that text. None also when an option holds media (inline image crops):
    the processor expands those placeholders, so option text after them no longer maps to the prompt's
    characters. None for ``marker`` when the marker is not actually there.
    """
    if pool not in POINTER_POOLS:
        raise ValueError(f"unknown pointer pool {pool!r} (one of {', '.join(POINTER_POOLS)})")
    start = text.rfind("\nOptions:\n")
    end_marker = text.find("\n\nReply with only", start)
    if start < 0 or end_marker < 0 or "<|vision_start|>" in text[start:]:
        return None
    pos, heads = start + len("\nOptions:"), []
    for code in codes[:n]:
        head = text.find(f"\n{code}: ", pos, end_marker)
        if head < 0:
            return None
        heads.append(head)
        pos = head + 1
    bounds = heads[1:] + [end_marker]
    spans = [(h + len(f"\n{c}: "), b) for h, c, b in zip(heads, codes, bounds)]
    if pool != "marker":
        return spans
    marked = []
    for lo, hi in spans:
        if not text[lo:hi].endswith(POINTER_MARKER):
            return None
        marked.append((hi - len(POINTER_MARKER), hi))
    return marked


def pointer_prompt(text: str, codes: list[str], n: int, pool: str) -> str:
    """The prompt a pointer pool reads. ``marker`` appends ``POINTER_MARKER`` to each option line.

    Options that contain media are left unchanged: those questions get no pointer term.
    """
    if pool != "marker":
        return text
    spans = option_spans(text, codes, n)
    if not spans:
        return text
    for _, hi in reversed(spans):
        text = text[:hi] + POINTER_MARKER + text[hi:]
    return text


def make_example(record: dict[str, Any], key: str, tokenizer, processor, codes: list[str], *,
                 media=lambda values: list(values or []), rng: random.Random | None = None,
                 with_target: bool = True, loaded: tuple[list, list] | None = None,
                 reverse: bool = False, pointer_pool: str = "mean") -> dict[str, Any]:
    """One question of a record as the model reads it: prompt text, media, target (options shuffled by ``rng``).

    Without ``with_target`` (inference) the target is uniform and ``keys`` gives the option order.
    ``loaded`` passes the record's already decoded (images, videos). ``reverse`` lists a choice question's
    options in reverse order (the runtime's ``permutation_average`` second pass).
    """
    raw = record["questions"][key]
    sources = media(record.get("videos"))
    if loaded is None:
        loaded = ([load_image(v) for v in media(record.get("images"))], [load_video(v) for v in sources])
    images, videos = loaded
    lowered = None
    if is_multimodal(raw):
        if processor is None:
            raise ValueError("grounded questions need a checkpoint with a vision processor")
        lowered = lower(raw, images, videos, sources, record.get("coords", "pixel"),
                        resolve=lambda value: media([value])[0])
        raw, images, videos = lowered.question, lowered.images, lowered.videos
    question = normalize_question(raw)
    if with_target:
        target = target_distribution(question, record["answers"][key])
    else:
        target = [1.0 / len(question.keys)] * len(question.keys)
    rendered = question.rendered
    keys = list(question.keys)
    if reverse and question.kind == "choice" and len(keys) > 1:
        rendered = dict(rendered, criteria=dict(reversed(list(rendered["criteria"].items()))))
        target, keys = target[::-1], keys[::-1]
    elif rng is not None:
        before = list(rendered.get("criteria") or {})
        rendered, target = permute_choice(question, target, rng)
        after = list(rendered.get("criteria") or {})
        if before != after:
            keys = [keys[before.index(k)] for k in after]
    if lowered is not None and lowered.inline:
        text = inline_prompt(processor, record.get("state"), rendered, codes, lowered)
        images, videos = ordered_media(lowered, rendered)
    else:
        text = prompt_text(
            processor if (images or videos) else tokenizer,
            record.get("state"),
            rendered,
            codes,
            len(images),
            len(videos),
        )
    text = pointer_prompt(text, codes, len(target), pointer_pool)
    return {
        "text": text,
        "images": images,
        "videos": videos,
        "target": target,
        "kind": question.kind,
        "keys": keys,
        "weight": float(record.get("weight", 1.0)),
        "spans": option_spans(text, codes, len(target), pointer_pool),
        "id": record.get("id"),
        "question": key,
    }


class Collator:
    """Left-padded batches, the way the runtime batches questions (the readout reads position -1)."""

    def __init__(self, tokenizer, processor, label_smoothing: float = 0.0, spans: bool = False):
        self.tokenizer = tokenizer
        self.processor = processor
        self.label_smoothing = float(label_smoothing)
        self.spans = spans  # also return option_index (token -> option, -1 elsewhere) for the pointer readout
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("tokenizer has no pad token")

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [item["text"] for item in items]
        images = [image for item in items for image in item["images"]]
        videos = [video for item in items for video in item["videos"]]
        if images or videos:
            kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
            if self.spans:
                kwargs["return_offsets_mapping"] = True
            if images:
                kwargs["images"] = images
            if videos:
                kwargs["videos"] = [video.frames for video in videos]
                kwargs["video_metadata"] = [video.metadata() for video in videos]
            inputs = dict(self.processor(**kwargs))
            inputs.pop("token_type_ids", None)
            if self.spans:
                offsets = inputs.pop("offset_mapping").tolist()
                inputs["option_index"] = self._option_index(items, offsets, inputs["input_ids"].shape[1])
        else:
            encoded = self.tokenizer(texts, add_special_tokens=False, return_offsets_mapping=self.spans)
            ids = encoded["input_ids"]
            width = max(len(s) for s in ids)
            input_ids = torch.full((len(ids), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for row, sequence in enumerate(ids):
                input_ids[row, width - len(sequence) :] = torch.as_tensor(sequence)
                mask[row, width - len(sequence) :] = 1
            inputs = {"input_ids": input_ids, "attention_mask": mask}
            if self.spans:
                # left padding: put each row's offsets where its tokens are; padding gets (0, 0)
                offsets = [[(0, 0)] * (width - len(o)) + list(o) for o in encoded["offset_mapping"]]
                inputs["option_index"] = self._option_index(items, offsets, width)
        counts = torch.tensor([len(item["target"]) for item in items])
        targets = torch.zeros((len(items), MAX_OPTIONS))
        for row, item in enumerate(items):
            target = torch.tensor(item["target"])
            if self.label_smoothing > 0 and len(target) > 1:
                target = target * (1 - self.label_smoothing) + self.label_smoothing / len(target)
            targets[row, : len(target)] = target
        return {
            "inputs": inputs,
            "counts": counts,
            "targets": targets,
            "weights": torch.tensor([item["weight"] for item in items]),
            "kinds": [item["kind"] for item in items],
        }


    @staticmethod
    def _option_index(items: list[dict[str, Any]], offsets: list[list], width: int) -> torch.Tensor:
        """``[B, width]``: the option each token belongs to (-1 elsewhere), from character offsets.

        The processor expands media placeholders before tokenizing, so its offsets index the expanded text.
        All media come before the options (``option_spans`` checks), so the options sit at the end of both
        strings and the expanded offset of a prompt character is ``char + (expanded length - prompt length)``.
        """
        option_index = torch.full((len(items), width), -1, dtype=torch.long)
        for row, (item, row_offsets) in enumerate(zip(items, offsets)):
            spans = item.get("spans") or []
            if not spans:
                continue
            shift = max(end for _, end in row_offsets) - len(item["text"])
            for t, (start, end) in enumerate(row_offsets):
                if end <= start:
                    continue
                for j, (lo, hi) in enumerate(spans):
                    # overlap, not containment: a word token carries its leading space (" No")
                    if start < hi + shift and end > lo + shift:
                        option_index[row, t] = j
        return option_index


class TokenBudgetBatches(torch.utils.data.Sampler):
    """Length-grouped batches capped by padded tokens and size, sharded evenly over ranks.

    Each epoch: shuffle, sort within windows of ~``window`` examples by length, cut batches whose
    ``rows x longest`` stays within ``max_batch_tokens``, shuffle the batches, then give every rank the same
    number of batches (the tail that does not divide evenly is dropped).
    """

    def __init__(
        self,
        lengths: list[int],
        max_batch_tokens: int,
        max_batch_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        shuffle: bool = True,
        window: int = 4096,
    ):
        self.lengths = lengths
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        self.rank, self.world_size = rank, world_size
        self.seed, self.shuffle, self.window = seed, shuffle, window
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _all_batches(self) -> list[list[int]]:
        order = list(range(len(self.lengths)))
        rng = random.Random(f"{self.seed}|{self.epoch}")
        if self.shuffle:
            rng.shuffle(order)
        batches: list[list[int]] = []
        for start in range(0, len(order), self.window):
            window = sorted(order[start : start + self.window], key=self.lengths.__getitem__)
            batch: list[int] = []
            longest = 0
            for index in window:
                length = self.lengths[index]
                grown = max(longest, length) * (len(batch) + 1)
                if batch and (grown > self.max_batch_tokens or len(batch) >= self.max_batch_size):
                    batches.append(batch)
                    batch, longest = [], 0
                batch.append(index)
                longest = max(longest, length)
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._all_batches()
        per_rank = len(batches) // self.world_size
        return iter(batches[self.rank * per_rank : (self.rank + 1) * per_rank])

    def __len__(self) -> int:
        return len(self._all_batches()) // self.world_size


def summarize(dataset: DecisionDataset) -> dict[str, Any]:
    tokens = [e.tokens for e in dataset.entries]
    if not tokens:
        return {"examples": 0}
    tokens.sort()
    return {
        "examples": len(tokens),
        "tokens_mean": round(sum(tokens) / len(tokens), 1),
        "tokens_p50": tokens[len(tokens) // 2],
        "tokens_p99": tokens[min(len(tokens) - 1, math.ceil(0.99 * len(tokens)))],
        "tokens_max": tokens[-1],
    }
