"""Validate and serve the Decision Index HTTP request format."""

import json
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

MAX_BODY = 64 * 1024 * 1024


class BadRequest(ValueError):
    pass


def check_media(values: Any, field: str, allow_urls: bool, media_root: Path | None) -> list[str]:
    """Media references the server may open: data: URLs; paths inside --media_root; http(s) with --allow_urls."""
    if values is None:
        return []
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise BadRequest(f"{field} must be a list of strings (data: URLs, URLs or relative paths)")
    for value in values:
        if value.startswith("data:"):
            continue
        if value.startswith(("http://", "https://")):
            if not allow_urls:
                raise BadRequest(f"{field}: http(s) URLs are disabled on this server (start it with --allow_urls), "
                                 "send the file as a data: URL instead")
            continue
        if media_root is None:
            raise BadRequest(f"{field}: file paths are disabled (no --media_root); send a data: URL")
        path = (media_root / value).resolve()
        if not str(path).startswith(str(media_root.resolve())) or Path(value).is_absolute():
            raise BadRequest(f"{field}: paths must be relative and stay inside the media root")
        if not path.exists():
            raise BadRequest(f"{field}: {value} not found under the media root")
    return values


def check_request(body: Any, allow_urls: bool, media_root: Path | None) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise BadRequest('"questions" is a non-empty object: {question id: {"type": ..., ...}}')
    for key, question in questions.items():
        if not isinstance(question, dict) or question.get("type") not in ("choice", "noul", "score"):
            raise BadRequest(f'question "{key}": "type" must be choice, noul or score')
    record = {"state": body.get("state"), "questions": questions,
              "images": check_media(body.get("images"), "images", allow_urls, media_root),
              "videos": check_media(body.get("videos"), "videos", allow_urls, media_root)}
    if "coords" in body:
        record["coords"] = body["coords"]
    return record

def handler_type(decider, check_request, max_body, name, ready):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if urlsplit(self.path).path == "/health":
                self.reply(200, {"status": "ready", "model": name, **ready})
            else:
                self.reply(404, {"error": "not_found"})

        def do_POST(self):
            # Keep the nginx gate_probe query parameter out of route matching.
            if urlsplit(self.path).path != "/v1/systemone":
                self.reply(404, {"error": "not_found"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size <= 0 or size > max_body:
                    raise ValueError("Invalid request body length")
                request = check_request(json.loads(self.rfile.read(size)), False, None)
            except (TypeError, ValueError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            try:
                started = time.monotonic()
                with lock:
                    answers = decider.decide(request)
                self.reply(200, {"model": name, "answers": answers,
                                 "usage": {"latency_ms": round((time.monotonic() - started) * 1000, 1)}})
            except (TypeError, ValueError, RuntimeError) as exc:
                self.log_error("Pointer inference failed: %s", exc)
                self.reply(500, {"error": "Pointer inference failed"})

    return Handler
