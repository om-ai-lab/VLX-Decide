#!/usr/bin/env python3
"""One-shot VLX-Decide sanity check for the NVIDIA x86_64 Docker image.

Loads the published package, runs a text ``choice`` question and a ``noul``
verification, and prints the result as JSON. With ``--image`` it also runs an
image question rendered as ``marks`` on normalized 0-1000 coordinates.

    python scripts/smoke_decision.py --model resources/VLX-Decide-1.0-2B

Exits non-zero if the probabilities are not a valid distribution, so it can be
used as the image's post-build check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow `python scripts/smoke_decision.py` from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlx_decide_runtime import VLXDecide  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.environ.get("VLX_MODEL", "resources/VLX-Decide-1.0-2B"),
                        help="local package directory or Hugging Face repository id")
    parser.add_argument("--device", default=os.environ.get("VLX_DEVICE", "cuda:0"))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("VLX_BATCH_SIZE", "1")))
    parser.add_argument("--verify", choices=("size", "full"), default=os.environ.get("VLX_VERIFY", "size"))
    parser.add_argument("--image", help="optional image path for a marks-rendered choice question")
    return parser.parse_args()


def check(answer: dict, keys: set[str]) -> None:
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != keys:
        raise SystemExit(f"unexpected probability keys: {probabilities}")
    total = sum(probabilities.values())
    if not 0.999 <= total <= 1.001:
        raise SystemExit(f"probabilities do not sum to 1: {total}")


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model).expanduser()
    path_like = model_dir.is_dir() or args.model.startswith((".", "/", "~"))
    if path_like and not model_dir.is_dir():
        raise SystemExit(f"model package not found: {args.model}")
    print(f"loading {args.model} on {args.device}", flush=True)
    model = VLXDecide.from_pretrained(
        args.model, device=args.device, batch_size=args.batch_size, verify=args.verify
    )

    record: dict = {
        "state": "Mars is called the red planet. Venus is the second planet from the Sun.",
        "questions": {
            "planet": {
                "type": "choice",
                "instructions": "Which planet is called the red planet?",
                "criteria": {"mars": "Mars", "venus": "Venus"},
            },
            "grounded": {
                "type": "noul",
                "instructions": "Is it true that Mars is the second planet from the Sun?",
            },
        },
    }
    if args.image:
        record["images"] = [str(args.image)]
        record["coords"] = "norm1000"
        record["questions"]["region"] = {
            "type": "choice",
            "render": "marks",
            "instructions": "Choose the box around the left half of the image.",
            "criteria": {
                "left": {"region": {"image": 0, "bbox": [0, 0, 500, 1000]}},
                "right": {"region": {"image": 0, "bbox": [500, 0, 1000, 1000]}},
            },
        }

    answers = model.decide(record)
    check(answers["planet"], {"mars", "venus"})
    if "region" in answers:
        check(answers["region"], {"left", "right"})
    if not 0.0 <= answers["grounded"]["noul"] <= 1.0:
        raise SystemExit(f"invalid noul probability: {answers['grounded']['noul']}")

    print(json.dumps(answers, ensure_ascii=False, indent=2))
    print("smoke test passed", flush=True)


if __name__ == "__main__":
    main()
