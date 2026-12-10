
"""Questions, targets and prompts: the training side of the code-readout code-readout v1 contract.

The shared decision runtime handles prompt rendering and question validation, so a
question is rendered for training exactly as ``model.system_one`` renders it at inference.

Targets (the ``answers`` of a training record) are turned into a probability over the question's options
in ``Question.keys`` order:

    choice  "key"                     one-hot on that option
            {"key": p, ...}           soft target (missing keys get 0; renormalised)
    noul    true / false              one-hot
            0.83                      P(true)
            {"true": p, "false": q}   soft target
    score   2                         one-hot on level index 2 (levels are 0-based, in criteria order)
            2.4                       expected level: split between levels 2 and 3 (0.6 / 0.4)
            [p0, p1, ...]             soft target over the levels
            {"0": p0, ...}            soft target over the levels
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .compat.core_format import MAX_OPTIONS, answer_codes  # noqa: F401  (re-exported)
from .compat.core_runtime import (
    IMAGE_TOKEN,
    VIDEO_TOKEN,
    Question,
    image_messages,
    normalize_question,
    render,
    video_messages,
)

PROMPT = "code-readout"


def target_distribution(question: Question, answer: Any) -> list[float]:
    """The target probability of every option of ``question`` (``question.keys`` order)."""
    n = len(question.keys)
    kind = question.kind
    if kind == "choice":
        if isinstance(answer, str):
            if answer not in question.keys:
                raise ValueError(f"answer {answer!r} is not an option ({question.keys})")
            return _one_hot(n, question.keys.index(answer))
        if isinstance(answer, Mapping):
            return _from_mapping(question.keys, answer)
        raise ValueError("a choice answer is an option key or a {key: probability} mapping")
    if kind == "noul":
        if isinstance(answer, bool):
            return _one_hot(2, int(answer))
        if isinstance(answer, str) and answer in ("true", "false"):
            return _one_hot(2, int(answer == "true"))
        if isinstance(answer, (int, float)):
            p = float(answer)
            if not 0.0 <= p <= 1.0:
                raise ValueError("a numeric noul answer is P(true) in [0, 1]")
            return [1.0 - p, p]
        if isinstance(answer, Mapping):
            return _from_mapping(["false", "true"], {str(k).lower(): v for k, v in answer.items()})
        raise ValueError("a noul answer is a bool, P(true) or a {false, true} mapping")
    if kind == "score":
        if isinstance(answer, bool):
            raise ValueError("a score answer is a level index, an expected level or a distribution")
        if isinstance(answer, int):
            if not 0 <= answer < n:
                raise ValueError(f"score level {answer} outside 0..{n - 1}")
            return _one_hot(n, answer)
        if isinstance(answer, float):
            if not 0.0 <= answer <= n - 1:
                raise ValueError(f"expected score {answer} outside 0..{n - 1}")
            low = math.floor(answer)
            high = min(low + 1, n - 1)
            values = [0.0] * n
            values[low] += 1.0 - (answer - low)
            values[high] += answer - low
            return values
        if isinstance(answer, Sequence) and not isinstance(answer, str):
            if len(answer) != n:
                raise ValueError(f"a score distribution needs {n} values")
            return _normalise([float(v) for v in answer])
        if isinstance(answer, Mapping):
            return _from_mapping(question.keys, {str(k): v for k, v in answer.items()})
    raise ValueError(f"unsupported answer {answer!r} for a {kind} question")


def _one_hot(n: int, index: int) -> list[float]:
    values = [0.0] * n
    values[index] = 1.0
    return values


def _from_mapping(keys: Sequence[str], answer: Mapping[str, Any]) -> list[float]:
    unknown = set(answer) - set(keys)
    if unknown:
        raise ValueError(f"answer names unknown options {sorted(unknown)}")
    return _normalise([float(answer.get(k, 0.0)) for k in keys])


def _normalise(values: list[float]) -> list[float]:
    if any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
        raise ValueError("target probabilities must be finite, non-negative and not all zero")
    total = sum(values)
    return [v / total for v in values]


def permute_choice(
    question: Question, target: list[float], rng: random.Random
) -> tuple[dict[str, Any], list[float]]:
    """A choice question with its options shuffled, and the target in the new order.

    Only ``choice`` questions are shuffled: ``noul`` has a fixed false/true order and ``score`` levels are
    ordinal (code order = level order), as at inference.
    """
    rendered = question.rendered
    if question.kind != "choice" or len(question.keys) < 2:
        return rendered, target
    order = list(range(len(question.keys)))
    rng.shuffle(order)
    criteria = rendered["criteria"]
    keys = question.keys
    shuffled = dict(rendered, criteria={keys[i]: criteria[keys[i]] for i in order})
    return shuffled, [target[i] for i in order]


def prompt_text(
    tokenizer_or_processor,
    state: Any,
    rendered: dict[str, Any],
    codes: Sequence[str],
    n_images: int = 0,
    n_videos: int = 0,
) -> str:
    """The exact prompt string the shared runtime builds for this question."""
    if n_videos:
        messages = video_messages(PROMPT, state, rendered, codes, n_images, n_videos)
    elif n_images:
        messages = image_messages(PROMPT, state, rendered, codes, n_images)
    else:
        return render(tokenizer_or_processor, PROMPT, state, rendered, codes)
    text = tokenizer_or_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if text.count(IMAGE_TOKEN) != n_images or text.count(VIDEO_TOKEN) != n_videos:
        raise ValueError("the state or question contains a literal image or video placeholder token")
    return text


__all__ = [
    "MAX_OPTIONS",
    "Question",
    "answer_codes",
    "normalize_question",
    "permute_choice",
    "prompt_text",
    "target_distribution",
]
