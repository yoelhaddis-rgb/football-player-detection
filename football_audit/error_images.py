"""Overlay images for the error analysis (optional ``viz`` extra, Pillow imported lazily).

Colours: green = matched target, red = missed target, grey = referee, blue = true positive,
orange = false positive. Predictions below the confidence cut and ignored predictions are not
drawn. The error being shown gets a thick border. An example is the full frame scaled to 1280 px
wide with, below it, a crop around the error box at up to 3x; the manual-sample file is that crop.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .evaluate import Box

if TYPE_CHECKING:
    from .errors import Analysis, ErrorRecord

COLOURS = {
    "matched": (46, 204, 64),
    "missed": (230, 30, 30),
    "referee": (150, 150, 150),
    "tp": (30, 144, 255),
    "fp": (255, 140, 0),
}
LEGEND = "green matched | red missed | grey referee | blue TP | orange FP"
FULL_WIDTH = 1280
ZOOM = 3.0
MAX_CROP_SIDE = 1200
MIN_PAD = 60.0
JPEG_QUALITY = 90

Shape = tuple[Box, str]


class VizUnavailable(ImportError):
    """Raised when Pillow is missing."""


def require_pillow() -> tuple[Any, Any]:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise VizUnavailable("Pillow is not installed (viz extra)") from exc
    return Image, ImageDraw


def scene(analysis: "Analysis", record: "ErrorRecord") -> list[Shape]:
    """All boxes to draw for the frame of ``record``."""
    frame = analysis.frames[record.frame_index]
    match = analysis.matches[record.frame_index]
    shapes: list[Shape] = [(r, "referee") for r in frame.referees]
    for box, score in zip(frame.targets, match.target_scores):
        found = score is not None and score >= analysis.conf
        shapes.append((box, "matched" if found else "missed"))
    for p in match.predictions:
        if p.score >= analysis.conf and p.status in ("tp", "fp"):
            shapes.append((p.box, p.status))
    return shapes


def _draw(
    draw: Any, shapes: list[Shape], scale: float, origin: tuple[float, float], error: Box
) -> None:
    for box, colour in sorted(shapes, key=lambda s: s[1] in ("tp", "fp")):  # predictions on top
        width = 4 if box == error and colour in ("missed", "fp") else 2
        corners = [
            (box[0] - origin[0]) * scale,
            (box[1] - origin[1]) * scale,
            (box[2] - origin[0]) * scale,
            (box[3] - origin[1]) * scale,
        ]
        draw.rectangle(corners, outline=COLOURS[colour], width=width)


def _crop_window(record: "ErrorRecord", width: float, height: float) -> Box:
    x1, y1, x2, y2 = record.box
    pad = max(MIN_PAD, 0.75 * max(x2 - x1, y2 - y1))
    return max(0.0, x1 - pad), max(0.0, y1 - pad), min(width, x2 + pad), min(height, y2 + pad)


def _crop(image: Any, shapes: list[Shape], record: "ErrorRecord") -> Any:
    _, image_draw = require_pillow()
    window = _crop_window(record, *image.size)
    side = max(window[2] - window[0], window[3] - window[1])
    scale = min(ZOOM, MAX_CROP_SIDE / side)
    region = image.crop(tuple(int(v) for v in window))
    region = region.resize((round(region.width * scale), round(region.height * scale)))
    _draw(image_draw.Draw(region), shapes, scale, (int(window[0]), int(window[1])), record.box)
    return region


def _frame_image(frames_dir: Path, record: "ErrorRecord") -> Any:
    image, _ = require_pillow()
    path = frames_dir / record.clip / record.file_name
    if not path.is_file():
        raise ValueError(f"frame image not found: {path}")
    with image.open(path) as source:
        return source.convert("RGB")


def _save(image: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=JPEG_QUALITY)


def write_crop(frames_dir: Path, analysis: "Analysis", record: "ErrorRecord", path: Path) -> None:
    image = _frame_image(frames_dir, record)
    _save(_crop(image, scene(analysis, record), record), path)


def write_example(
    frames_dir: Path, analysis: "Analysis", record: "ErrorRecord", path: Path
) -> None:
    pil_image, image_draw = require_pillow()
    image = _frame_image(frames_dir, record)
    shapes = scene(analysis, record)
    crop = _crop(image, shapes, record)
    window = _crop_window(record, *image.size)
    scale = FULL_WIDTH / image.width
    full = image.resize((FULL_WIDTH, round(image.height * scale)))
    draw = image_draw.Draw(full)
    _draw(draw, shapes, scale, (0.0, 0.0), record.box)
    draw.rectangle([v * scale for v in window], outline=(255, 255, 255), width=1)
    header = 18
    canvas = pil_image.new("RGB", (FULL_WIDTH, header + full.height + crop.height), (25, 25, 25))
    canvas.paste(full, (0, header))
    canvas.paste(crop, (0, header + full.height))
    label = f"{record.id} {record.clip}/{record.file_name} {record.primary} tags={record.tags}"
    image_draw.Draw(canvas).text((4, 3), f"{label} | {LEGEND}", fill=(230, 230, 230))
    _save(canvas, path)
