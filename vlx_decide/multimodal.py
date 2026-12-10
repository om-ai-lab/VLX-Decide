
"""Multimodal candidates: options that are regions, frames, segments, trajectories or media of their own.

The code-readout contract scores options that are written as text under answer codes. This module lets an option
(or the thing a question is about) point into the request's images and videos, or carry its own image or
clip, and *lowers* such a question to what the model reads. The same lowering is used for training,
evaluation and inference (``decide.py``), so the model always sees one format.

A grounded option is an object with ``text`` (optional) and one of:

    "region":     {"image": 0, "bbox": [x1, y1, x2, y2]}           box on an image of the request
                  {"image": 0, "point": [x, y]}                     point
                  {"image": 0, "polygon": [[x, y], ...]}            polygon / mask outline
                  {"video": 0, "time": 3.5, "bbox": [...]}          the same on a video frame
    "trajectory": {"image": 0, "points": [[x, y], ...]}             path drawn over an image (or video frame)
    "frame":      {"video": 0, "time": 3.5}                         one moment of a video
    "segment":    {"video": 0, "start": 1.0, "end": 2.5}            a span of a video
    "image":      "path | URL | data URL"                           the option's own image (a crop, a render)
    "video":      "path | URL | data URL"                           the option's own clip

Coordinates are pixels of the referenced image / video frame (``"coords": "norm1000"`` or ``"relative"`` on
the question or record for other units); times are seconds. A question may also have a ``"subject"`` in the
same form ("Does *this box* contain a person?" as a noul, "How crowded is *this segment*?" as a score).

``"render"`` on the question picks how grounded options are shown:

    "text"   (default) coordinates and times as JSON in the option text: boxes as ``{"bbox_2d": [...]}`` in
             Qwen's 0-1000 grounding scale, moments as seconds (the video prompt carries ``<t seconds>``
             stamps). Lowers to a plain code-readout request: the code-readout runtime runs it unchanged.
    "marks"  regions / points / trajectories drawn on a copy of the image (or of the video frame, added as an
             image) and labelled with the option key; the option text names its mark. Also a plain code-readout
             request.
    "media"  every grounded option gets its own visual right after its line in the option list: a crop for a
             region, the frame for a moment, a clip for a segment, the option's own image or video. This
             extends the prompt (``vlx-decide-code-readout-v1`` + inline option media); run it with ``decide.py``.

Questions without grounded options or subject are untouched, so their prompts stay byte-identical to the
official runtime's.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compat.core_format import SYSTEM_PROMPT, options, user_prompt
from .compat.core_runtime import IMAGE_TOKEN, VIDEO_TOKEN, Video, load_image, load_video

RENDER_MODES = ("text", "marks", "media")
COORDS = ("pixel", "norm1000", "relative")
GROUNDING = ("region", "frame", "segment", "trajectory", "image", "video")
CANDIDATE_KEYS = set(GROUNDING) | {"text"}
CROP_CONTEXT = 0.15  # crops keep this much context around the box on each side
MIN_CROP = 64
PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40), (128, 0, 0)]


def is_candidate(value: Any) -> bool:
    return (isinstance(value, Mapping) and bool(value) and set(value) <= CANDIDATE_KEYS
            and any(k in value for k in GROUNDING))


def is_multimodal(question: Mapping[str, Any]) -> bool:
    """Whether a question needs lowering (grounded options, a subject or a render mode)."""
    if not isinstance(question, Mapping):
        return False
    if "render" in question or "subject" in question:
        return True
    criteria = question.get("criteria")
    return isinstance(criteria, Mapping) and any(is_candidate(v) for v in criteria.values())


@dataclass
class Lowered:
    """One question as the model reads it."""

    question: dict[str, Any]  # a plain System One question (criteria values are text)
    images: list[Any]  # request images, possibly marked, then added frame images
    videos: list[Video]
    option_media: dict[str, list[tuple[str, Any]]] = field(default_factory=dict)  # key -> [("image"|"video", x)]
    subject_media: list[tuple[str, Any]] = field(default_factory=list)  # shown after the "Subject:" line

    @property
    def inline(self) -> bool:
        return bool(self.subject_media) or any(self.option_media.values())


# ---------------------------------------------------------------------------------------------- geometry


def _to_pixels(points: Sequence[Sequence[float]], size: tuple[int, int], coords: str) -> list[tuple[float, float]]:
    width, height = size
    if coords == "pixel":
        scale = (1.0, 1.0)
    elif coords == "norm1000":
        scale = (width / 1000.0, height / 1000.0)
    elif coords == "relative":
        scale = (float(width), float(height))
    else:
        raise ValueError(f"coords must be one of {COORDS}")
    out = []
    for point in points:
        if len(point) != 2:
            raise ValueError("a point is [x, y]")
        out.append((float(point[0]) * scale[0], float(point[1]) * scale[1]))
    return out


def _norm1000(points: list[tuple[float, float]], size: tuple[int, int]) -> list[list[int]]:
    width, height = size
    return [[max(0, min(1000, round(x / width * 1000))), max(0, min(1000, round(y / height * 1000)))]
            for x, y in points]


def _shape(spec: Mapping[str, Any]) -> tuple[str, list[Sequence[float]]]:
    if "bbox" in spec:
        x1, y1, x2, y2 = spec["bbox"]
        if x2 <= x1 or y2 <= y1:
            raise ValueError("a bbox is [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        return "bbox", [[x1, y1], [x2, y2]]
    if "point" in spec:
        return "point", [spec["point"]]
    if "polygon" in spec:
        if len(spec["polygon"]) < 3:
            raise ValueError("a polygon needs at least 3 points")
        return "polygon", list(spec["polygon"])
    if "points" in spec:
        if len(spec["points"]) < 2:
            raise ValueError("a trajectory needs at least 2 points")
        return "trajectory", list(spec["points"])
    raise ValueError("a region has a bbox, point or polygon; a trajectory has points")


# ---------------------------------------------------------------------------------------------- media


def _seconds(value: float) -> str:
    return f"{float(value):.1f} seconds"


class _Media:
    """The request's images and videos plus frames grabbed from the videos (cached per (video, time))."""

    def __init__(self, images: list[Any], videos: list[Video], video_sources: list[Any]):
        self.images = list(images)
        self.videos = list(videos)
        self.sources = list(video_sources) + [None] * (len(videos) - len(video_sources))
        self._frames: dict[tuple[int, float], Any] = {}

    def video(self, index: int) -> Video:
        if not 0 <= index < len(self.videos):
            raise ValueError(f"no video {index} in the request ({len(self.videos)} videos)")
        return self.videos[index]

    def image(self, index: int):
        if not 0 <= index < len(self.images):
            raise ValueError(f"no image {index} in the request ({len(self.images)} images)")
        return self.images[index]

    def frame(self, index: int, time: float):
        """The video frame at ``time``: decoded exactly from a local file, else the nearest sampled frame."""
        key = (index, round(float(time), 3))
        if key in self._frames:
            return self._frames[key]
        from PIL import Image

        video = self.video(index)
        duration = video.total_frames / video.fps
        if not 0 <= float(time) <= duration + 1e-6:
            raise ValueError(f"time {time} outside video {index} (0 to {duration:.2f} s)")
        frame = None
        source = self.sources[index]
        if isinstance(source, str) and not source.startswith(("data:", "http://", "https://")):
            frame = _decode_frame(source, float(time))
        if frame is None:
            nearest = min(range(len(video.indices)), key=lambda i: abs(video.indices[i] / video.fps - float(time)))
            frame = Image.fromarray(video.frames[nearest])
        self._frames[key] = frame
        return frame

    def clip(self, index: int, start: float, end: float) -> Video:
        """Frames of ``[start, end]`` at the runtime's 2 per second, as a video of its own."""
        video = self.video(index)
        if end <= start:
            raise ValueError("a segment needs end > start")
        times, t = [], float(start)
        while t <= float(end) + 1e-6 and len(times) < 32:
            times.append(t)
            t += 0.5
        import numpy as np

        frames = [np.asarray(self.frame(index, min(t, video.total_frames / video.fps)).convert("RGB"))
                  for t in times]
        return load_video(frames)


def _decode_frame(path: str, time: float):
    try:
        import cv2
        from PIL import Image
    except ImportError:
        return None
    if not Path(path).expanduser().is_file():
        return None
    capture = cv2.VideoCapture(str(Path(path).expanduser()))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, time * 1000.0)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _crop(image, pixels: list[tuple[float, float]]):
    xs, ys = [p[0] for p in pixels], [p[1] for p in pixels]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    pad_x = max((x2 - x1) * CROP_CONTEXT, (MIN_CROP - (x2 - x1)) / 2, 0)
    pad_y = max((y2 - y1) * CROP_CONTEXT, (MIN_CROP - (y2 - y1)) / 2, 0)
    box = (max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
           min(image.width, int(x2 + pad_x + 0.5)), min(image.height, int(y2 + pad_y + 0.5)))
    return image.convert("RGB").crop(box)


def _draw(image, marks: list[tuple[str, str, list[tuple[float, float]], int]]):
    """A copy of ``image`` with every (label, shape, pixels, colour index) drawn and labelled.

    Labels avoid each other: each tries its shape's anchor points (a path's end first, then along it; a box's
    corners) and takes the first spot that overlaps no earlier label.
    """
    import math

    from PIL import ImageDraw, ImageFont

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(min(canvas.size) / 200))
    try:
        font = ImageFont.load_default(size=max(12, round(min(canvas.size) / 30)))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    anchors: list[list[tuple[float, float]]] = []
    for label, shape, pixels, colour in marks:
        rgb = PALETTE[colour % len(PALETTE)]
        if shape == "bbox":
            (x1, y1), (x2, y2) = pixels
            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=width)
            anchors.append([(x1, y1), (x1, y2 + 1e-3), (x2, y1), (x1 + width, y1 + 30), (x2, y2)])
        elif shape == "point":
            (x, y), r = pixels[0], width * 3
            draw.ellipse([x - r, y - r, x + r, y + r], outline=rgb, width=width)
            draw.ellipse([x - width, y - width, x + width, y + width], fill=rgb)
            anchors.append([(x + r, y - r), (x + r, y + 3 * r), (x - 4 * r, y - r), (x - 4 * r, y + 3 * r)])
        elif shape == "polygon":
            draw.line(pixels + [pixels[0]], fill=rgb, width=width, joint="curve")
            anchors.append(sorted(pixels, key=lambda p: (p[1], p[0])))
        else:  # trajectory: polyline with an arrowhead at the end
            draw.line(pixels, fill=rgb, width=width, joint="curve")
            (x0, y0), (x1, y1) = pixels[-2], pixels[-1]
            angle, size = math.atan2(y1 - y0, x1 - x0), width * 4
            head = [(x1, y1),
                    (x1 - size * math.cos(angle - 0.5), y1 - size * math.sin(angle - 0.5)),
                    (x1 - size * math.cos(angle + 0.5), y1 - size * math.sin(angle + 0.5))]
            draw.polygon(head, fill=rgb)
            along = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                     for a, b in zip(pixels[::-1], pixels[-2::-1]) for t in (0.0, 0.5)]
            anchors.append(along + [pixels[0]])
    placed: list[tuple[float, float, float, float]] = []
    for (label, _, _, colour), spots in zip(marks, anchors):
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        w, h = right - left + 4, bottom - top + 6
        best = None
        for ax, ay in spots:
            for dx, dy in ((0, -h - 2), (2, 2), (-w - 2, -h - 2), (-w - 2, 2)):
                x = min(max(0, ax + dx), canvas.width - w)
                y = min(max(0, ay + dy), canvas.height - h)
                box = (x, y, x + w, y + h)
                if best is None:
                    best = box
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                    best = box
                    break
            else:
                continue
            break
        placed.append(best)
        draw.rectangle(best, fill=PALETTE[colour % len(PALETTE)])
        draw.text((best[0] + 2 - left, best[1] + 3 - top), label, fill=(255, 255, 255), font=font)
    return canvas


# ---------------------------------------------------------------------------------------------- lowering


class _Lowering:
    def __init__(self, media: _Media, mode: str, coords: str, resolve):
        self.media, self.mode, self.coords, self.resolve = media, mode, coords, resolve
        self.marks: dict[tuple[str, int, float | None], list] = {}  # ("image", i, None) | ("video", j, t)

    # surfaces: an image of the request, or a video frame -------------------------------------------------
    def surface(self, spec: Mapping[str, Any]):
        if "video" in spec:
            index, time = int(spec["video"]), float(spec.get("time", 0.0))
            frame = self.media.frame(index, time)
            return ("video", index, time), frame
        index = int(spec.get("image", 0))
        return ("image", index, None), self.media.image(index)

    def where(self, surface: tuple[str, int, float | None]) -> dict[str, Any]:
        kind, index, time = surface
        out: dict[str, Any] = {}
        if kind == "image":
            if len(self.media.images) > 1:
                out["image"] = index + 1
        else:
            if len(self.media.videos) > 1:
                out["video"] = index + 1
            out["time"] = _seconds(time)
        return out

    # one grounded value -> (text fragment, media list) ---------------------------------------------------
    def ground(self, key: str, value: Mapping[str, Any], colour: int) -> tuple[Any, list[tuple[str, Any]]]:
        text = value.get("text")
        described: dict[str, Any] = {}
        media: list[tuple[str, Any]] = []
        mode = self.mode
        for name in GROUNDING:
            if name not in value:
                continue
            spec = value[name]
            if name in ("region", "trajectory"):
                if not isinstance(spec, Mapping):
                    raise ValueError(f"{name} is an object")
                surface, picture = self.surface(spec)
                shape, raw = _shape(spec)
                if (name == "trajectory") != (shape == "trajectory"):
                    raise ValueError("a region has a bbox, point or polygon; a trajectory has points")
                pixels = _to_pixels(raw, picture.size, self.coords)
                if mode == "marks":
                    self.marks.setdefault(surface, []).append((key, shape, pixels, colour))
                    noun = {"bbox": "box", "point": "point", "polygon": "outline", "trajectory": "path"}[shape]
                    described["mark"] = f"{noun} labelled {key}"
                    described.update(self.where(surface) if surface[0] == "video" else {})
                    if surface[0] == "image" and len(self.media.images) > 1:
                        described["image"] = surface[1] + 1
                else:  # text, and media adds the crop (or the path drawn on its picture) to the coordinates
                    if mode == "media":
                        media.append(("image", _crop(picture, pixels) if shape != "trajectory" else
                                      _draw(picture, [(key, shape, pixels, colour)])))
                    norm = _norm1000(pixels, picture.size)
                    described.update(self.where(surface))
                    if shape == "bbox":
                        described["bbox_2d"] = norm[0] + norm[1]
                    elif shape == "point":
                        described["point_2d"] = norm[0]
                    elif shape == "polygon":
                        described["polygon_2d"] = norm
                    else:
                        described["trajectory_2d"] = norm
            elif name == "frame":
                index, time = int(spec.get("video", 0)), float(spec["time"])
                self.media.video(index)
                if mode == "media":
                    media.append(("image", self.media.frame(index, time)))
                if len(self.media.videos) > 1:
                    described["video"] = index + 1
                described["time"] = _seconds(time)
            elif name == "segment":
                index, start, end = int(spec.get("video", 0)), float(spec["start"]), float(spec["end"])
                if mode == "media":
                    media.append(("video", self.media.clip(index, start, end)))
                else:
                    self.media.video(index)
                if len(self.media.videos) > 1:
                    described["video"] = index + 1
                described["start"], described["end"] = _seconds(start), _seconds(end)
            elif name == "image":
                if mode != "media":
                    raise ValueError('an option with its own image needs "render": "media"')
                media.append(("image", load_image(self.resolve(spec))))
            elif name == "video":
                if mode != "media":
                    raise ValueError('an option with its own video needs "render": "media"')
                media.append(("video", load_video(self.resolve(spec))))
        if not described:
            return text, media
        if text is not None:
            described = {"description": text, **described}
        return described, media

    def finish(self) -> list[Any]:
        """Request images with their marks drawn, then one marked image per video frame that has marks."""
        images = list(self.media.images)
        for surface, marks in self.marks.items():
            kind, index, time = surface
            if kind == "image":
                images[index] = _draw(images[index], marks)
            else:
                images.append(_draw(self.media.frame(index, time), marks))
        return images


def lower(question: Mapping[str, Any], images: list[Any], videos: list[Video],
          video_sources: Sequence[Any] = (), coords: str = "pixel", resolve=lambda value: value) -> Lowered:
    """Lower one question with grounded options / subject to the plain question, media and option media.

    ``resolve`` maps an option's own image / video reference to a loadable one (e.g. under a media root).
    """
    mode = question.get("render", "text")
    if mode not in RENDER_MODES:
        raise ValueError(f"render must be one of {RENDER_MODES}")
    coords = question.get("coords", coords)
    lowering = _Lowering(_Media(images, videos, list(video_sources)), mode, coords, resolve)
    plain = {k: v for k, v in question.items() if k not in ("render", "subject", "coords")}
    option_media: dict[str, list[tuple[str, Any]]] = {}

    subject = question.get("subject")
    subject_media: list[tuple[str, Any]] = []
    if subject is not None:
        if not is_candidate(subject):
            raise ValueError(f"a subject is an object with one of {GROUNDING}")
        described, subject_media = lowering.ground("subject", subject, colour=0)
        instructions = question.get("instructions") or "Choose the best matching option."
        plain["instructions"] = f"{instructions}\nSubject: {json.dumps(described, ensure_ascii=False)}"

    criteria = question.get("criteria")
    if question.get("type") == "choice" and isinstance(criteria, Mapping):
        lowered = {}
        for colour, (key, value) in enumerate(criteria.items(), start=1):
            if is_candidate(value):
                described, media = lowering.ground(key, value, colour)
                lowered[key] = described
                if media:
                    option_media[key] = media
            else:
                lowered[key] = value
        plain["criteria"] = lowered

    return Lowered(plain, lowering.finish(), list(videos), option_media, subject_media)


# ---------------------------------------------------------------------------------------------- prompts


def inline_messages(state: Any, rendered: dict[str, Any], codes: Sequence[str], n_images: int, n_videos: int,
                    option_media: Mapping[str, list[tuple[str, Any]]],
                    subject_media: Sequence[tuple[str, Any]] = ()) -> list[dict[str, Any]]:
    """code-readout messages with the subject's media at the end of the question and each option's media right after
    its line (options in ``rendered`` order)."""
    text = user_prompt(state, rendered, codes)
    marker = "\n\nOptions:\n"
    head, rest = text[: text.rindex(marker)], text[text.rindex(marker) + len(marker):]
    keys, texts = options(rendered)
    lines = [f"{code}: {line}" for code, line in zip(codes, texts)]  # an option text may span lines
    if not rest.startswith("\n".join(lines) + "\n"):
        raise ValueError("unexpected code-readout prompt layout")
    if rendered["type"] != "choice":
        keys = []
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    content += [{"type": "video"} for _ in range(n_videos)]
    buffer = head
    for kind, _ in subject_media:
        content.append({"type": "text", "text": buffer})
        content.append({"type": kind})
        buffer = ""
    buffer += "\n\nOptions:\n"
    for i, key in enumerate(keys):
        buffer += lines[i]
        for kind, _ in option_media.get(key, ()):
            content.append({"type": "text", "text": buffer})
            content.append({"type": kind})
            buffer = ""
        buffer += "\n"
    buffer += rest[len("\n".join(lines[: len(keys)])) + 1:] if keys else rest
    content.append({"type": "text", "text": buffer})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def ordered_media(lowered: Lowered, rendered: dict[str, Any]) -> tuple[list[Any], list[Video]]:
    """Images and videos in prompt order: the request's, then each option's in ``rendered`` order."""
    images, videos = list(lowered.images), list(lowered.videos)
    for kind, item in lowered.subject_media:
        (images if kind == "image" else videos).append(item)
    for key in (rendered.get("criteria") or {}) if rendered["type"] == "choice" else ():
        for kind, item in lowered.option_media.get(key, ()):
            (images if kind == "image" else videos).append(item)
    return images, videos


def inline_prompt(processor, state: Any, rendered: dict[str, Any], codes: Sequence[str], lowered: Lowered) -> str:
    messages = inline_messages(state, rendered, codes, len(lowered.images), len(lowered.videos),
                               lowered.option_media, lowered.subject_media)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    images, videos = ordered_media(lowered, rendered)
    if text.count(IMAGE_TOKEN) != len(images) or text.count(VIDEO_TOKEN) != len(videos):
        raise ValueError("the state or question contains a literal image or video placeholder token")
    return text


def to_requests(record: Mapping[str, Any], *, coords: str = "pixel") -> list[dict[str, Any]]:
    """Decision-runtime requests for a record whose grounded questions use "text" or "marks".

    Questions that lower to the same media share one request. Returns
    ``[{"state", "questions", "images", "videos"}]`` for ``model.system_one(**request)``; videos are passed
    as the decoded ``Video`` objects. Raises for "media" questions, which need ``decide.py``.
    """
    images = [load_image(v) for v in record.get("images") or []]
    sources = list(record.get("videos") or [])
    videos = [load_video(v) for v in sources]
    coords = record.get("coords", coords)
    groups: dict[tuple, dict[str, Any]] = {}
    for key, question in (record.get("questions") or {}).items():
        lowered = lower(question, images, videos, sources, coords) if is_multimodal(question) else \
            Lowered(dict(question), images, videos)
        if lowered.inline:
            raise ValueError(f'question {key!r} uses "render": "media"; run it with decide.py')
        signature = tuple(id(i) for i in lowered.images)
        group = groups.setdefault(signature, {"state": record.get("state"), "questions": {},
                                              "images": lowered.images or None, "videos": videos or None})
        group["questions"][key] = lowered.question
    return list(groups.values())
