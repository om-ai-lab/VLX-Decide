
"""Run typed decisions with trained readout and Pointer heads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .compat.core_runtime import normalize_question, product_answer  # noqa: E402
from .data import Collator, load_media_processor, make_example  # noqa: E402
from .model import build_model, resolve_source  # noqa: E402
from .multimodal import is_multimodal  # noqa: E402


class Decider:
    def __init__(self, model: str, *, revision: str | None = None, device: str = "cuda:0", batch_size: int = 1,
                 permutation_average: bool = False, media_root: str | None = None,
                 attn_implementation: str | None = None):
        source = resolve_source(model, revision)
        self.model, self.tokenizer, self.codes = build_model(
            source, device=device, attn_implementation=attn_implementation
        )
        self.model.eval()
        self.processor = load_media_processor(source.path)
        self.collate = Collator(self.tokenizer, self.processor, spans=self.model.uses_spans)
        self.device, self.batch_size = device, batch_size
        self.permutation_average = permutation_average
        self.root = Path(media_root).expanduser() if media_root else None

    def _media(self, values: Any) -> list[Any]:
        if not values or self.root is None:
            return list(values or [])
        return [str(self.root / v) if isinstance(v, str) and not v.startswith(("/", "data:", "http", "~")) else v
                for v in values]

    def probabilities(self, examples: list[dict[str, Any]]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(examples), self.batch_size):
            chunk = examples[start:start + self.batch_size]
            batch = self.collate(chunk)
            inputs = {k: v.to(self.device) for k, v in batch["inputs"].items()}
            with torch.inference_mode():
                logits = self.model(batch["counts"].to(self.device), **inputs).float()
            probs = logits.softmax(-1).cpu()
            for row, example in enumerate(chunk):
                values = probs[row, : len(example["target"])].tolist()
                order = {k: i for i, k in enumerate(example["keys"])}
                out.append([values[order[k]] for k in example["canonical"]])
        return out

    def decide(self, record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record["images"] = self._media(record.get("images"))
        record["videos"] = self._media(record.get("videos"))
        from .compat.core_runtime import load_image, load_video

        loaded = ([load_image(v) for v in record["images"]], [load_video(v) for v in record["videos"]])
        examples, owners, answers = [], [], {}
        for key in record.get("questions") or {}:
            try:
                for reverse in (False, True) if self.permutation_average else (False,):
                    example = make_example(record, key, self.tokenizer, self.processor, self.codes,
                                           media=self._media, with_target=False, loaded=loaded, reverse=reverse,
                                           pointer_pool=self.model.pointer_pool)
                    example["canonical"] = list(example["keys"][::-1] if reverse else example["keys"])
                    examples.append(example)
                    owners.append(key)
            except ValueError as exc:
                answers[key] = {"type": record["questions"][key].get("type"), "error": "invalid_question",
                                "message": str(exc)}
        sums: dict[str, list[float]] = {}
        counts: dict[str, int] = {}
        for key, values in zip(owners, self.probabilities(examples)):
            if key in sums:
                sums[key] = [a + b for a, b in zip(sums[key], values)]
            else:
                sums[key] = values
            counts[key] = counts.get(key, 0) + 1
        for key, values in sums.items():
            question = _reported_question(record, key)
            answers[key] = product_answer(question, [v / counts[key] for v in values])
        return {key: answers[key] for key in record.get("questions") or {} if key in answers}


def _reported_question(record, key):
    question = record["questions"][key]
    if is_multimodal(question):
        # report options by their keys; the lowered text descriptions do not matter for the answer shape
        plain = {k: v for k, v in question.items() if k not in ("render", "subject", "coords")}
        if isinstance(plain.get("criteria"), dict) and plain.get("type") == "choice":
            plain["criteria"] = {k: None for k in plain["criteria"]}
        question = plain
    return normalize_question(question)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--media_root")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--permutation_average", action="store_true",
                        help="also score choice questions with their options reversed and average")
    args = parser.parse_args()
    decider = Decider(args.model, revision=args.revision, device=args.device, batch_size=args.batch_size,
                      permutation_average=args.permutation_average, media_root=args.media_root)
    hits = total = 0
    with open(args.data) as source, open(args.out, "w") as sink:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            answers = decider.decide(record)
            sink.write(json.dumps({"id": record.get("id"), "task": record.get("task"), "answers": answers}) + "\n")
            for key, gold in (record.get("answers") or {}).items():  # quick accuracy on hard labels
                answer = answers.get(key) or {}
                if answer.get("type") == "choice" and isinstance(gold, str):
                    hits += answer["choice"] == gold
                elif answer.get("type") == "noul" and isinstance(gold, bool):
                    hits += (answer["noul"] >= 0.5) == gold
                elif answer.get("type") == "score" and isinstance(gold, int):
                    hits += max(answer["probabilities"], key=answer["probabilities"].get) == str(gold)
                else:
                    continue
                total += 1
    print(f"wrote {args.out}" + (f"; top-1 agreement with given answers {hits}/{total}" if total else ""))


if __name__ == "__main__":
    main()
