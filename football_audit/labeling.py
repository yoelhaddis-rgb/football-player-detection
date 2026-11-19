"""Prepare, label and convert 30 hand-labeled frames with Label Studio.

Subcommands:

- ``select``: pick 30 frames from the evaluation manifest (tracked ``splits/manual_frames.json``).
- ``prepare``: write local Label Studio tasks and label config into ``data/manual``. The tasks
  carry no official boxes, so the labeler works blind.
- ``convert``: turn a Label Studio JSON export into ``gt_yoel.json``, with the same frame schema
  as ``gt_official.json``.

Label Studio serves the images from ``data/manual`` as local files. Start it with::

    export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
    export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data/manual"
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

DEFAULT_MANIFEST = Path("splits/eval_frames.json")
DEFAULT_SELECTION = Path("splits/manual_frames.json")
DEFAULT_FRAMES = Path("data/eval/frames")
DEFAULT_OUT = Path("data/manual")
DEFAULT_GT = DEFAULT_OUT / "gt_yoel.json"
CLIP_COUNT = 10
FRAME_INDEXES = (1, 4, 7)  # the 2nd, 5th and 8th manifest frame of a clip
LABELS = {"player": 1, "goalkeeper": 2, "referee": 3}
PERCENT_TOLERANCE = 0.5  # Label Studio may overshoot the image by float noise or a hair.
SELECTION_RULE = (
    "Take the sorted list of clips in splits/eval_frames.json. Choose 10 clips at indices "
    "round(i * (N - 1) / 9) for i = 0..9, where N is the number of clips. In each chosen clip "
    "take the 2nd, 5th and 8th frame of its manifest frames (sorted by file name). "
    "No randomness."
)
LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="player" background="#2f6fed" hotkey="1"/>
    <Label value="goalkeeper" background="#e8a317" hotkey="2"/>
    <Label value="referee" background="#d6336c" hotkey="3"/>
  </RectangleLabels>
</View>
"""


def frame_key(frame: dict[str, Any]) -> str:
    return f"{frame['clip_id']}/{frame['file_name']}"


def select_frames(manifest_frames: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return the 30 selected frames (3 per chosen clip) in clip and file order."""
    by_clip: dict[str, list[dict[str, str]]] = {}
    for frame in manifest_frames:
        by_clip.setdefault(frame["clip_id"], []).append(frame)
    clips = sorted(by_clip)
    if len(clips) < CLIP_COUNT:
        raise ValueError(f"need at least {CLIP_COUNT} clips, found {len(clips)}")
    indices = [round(i * (len(clips) - 1) / (CLIP_COUNT - 1)) for i in range(CLIP_COUNT)]
    picked: list[dict[str, str]] = []
    for index in indices:
        clip = clips[index]
        rows = sorted(by_clip[clip], key=lambda f: f["file_name"])
        if len(rows) <= max(FRAME_INDEXES):
            raise ValueError(f"{clip}: needs at least {max(FRAME_INDEXES) + 1} manifest frames")
        picked.extend(
            {k: rows[i][k] for k in ("clip_id", "file_name", "image_id")} for i in FRAME_INDEXES
        )
    return picked


def selection_bytes(frames: list[dict[str, str]]) -> bytes:
    document = {"selection_rule": SELECTION_RULE, "frames": frames}
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def load_selection(path: Path) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = json.loads(path.read_text())["frames"]
    return frames


def image_name(frame: dict[str, str]) -> str:
    return f"{frame['clip_id']}_{frame['file_name']}"


def build_tasks(frames: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Label Studio import tasks. No official boxes or predictions are included."""
    return [
        {
            "data": {
                "image": f"/data/local-files/?d=images/{quote(image_name(f))}",
                "clip_id": f["clip_id"],
                "file_name": f["file_name"],
                "image_id": f["image_id"],
            }
        }
        for f in frames
    ]


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def percent_to_pixel(percent: float, size: int, what: str, where: str) -> int:
    if percent < -PERCENT_TOLERANCE or percent > 100 + PERCENT_TOLERANCE:
        raise ValueError(f"{where}: {what} is outside the image ({percent:.3f}%)")
    return round(min(max(percent, 0.0), 100.0) / 100 * size)


def convert_result(item: dict[str, Any], where: str) -> dict[str, Any]:
    if item.get("type") != "rectanglelabels":
        raise ValueError(f"{where}: expected a rectangle label, got {item.get('type')!r}")
    value = item["value"]
    if value.get("rotation", 0) not in (0, 0.0):
        raise ValueError(f"{where}: rotation {value['rotation']} is not supported (must be 0)")
    names = value.get("rectanglelabels") or []
    if len(names) != 1:
        raise ValueError(f"{where}: expected exactly one label, got {names}")
    role = names[0]
    if role not in LABELS:
        raise ValueError(f"{where}: unknown label {role!r} (allowed: {', '.join(LABELS)})")
    width, height = int(item["original_width"]), int(item["original_height"])
    x1 = percent_to_pixel(value["x"], width, "x", where)
    y1 = percent_to_pixel(value["y"], height, "y", where)
    x2 = percent_to_pixel(value["x"] + value["width"], width, "x + width", where)
    y2 = percent_to_pixel(value["y"] + value["height"], height, "y + height", where)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{where}: empty box ({x1},{y1},{x2},{y2})")
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "role": role,
        "category_id": LABELS[role],
        "track_id": None,
    }


def convert_export(
    tasks: list[dict[str, Any]], frames: list[dict[str, str]], allow_empty: bool = False
) -> dict[str, Any]:
    """Convert a Label Studio JSON export to the gt_official.json frame schema."""
    selected = {frame_key(f): f for f in frames}
    by_key: dict[str, dict[str, Any]] = {}
    for item in tasks:
        data = item.get("data", {})
        key = f"{data.get('clip_id')}/{data.get('file_name')}"
        if key not in selected:
            raise ValueError(f"{key}: not in the selection")
        if key in by_key:
            raise ValueError(f"{key}: appears twice in the export")
        by_key[key] = item
    missing = [k for k in selected if k not in by_key]
    if missing:
        raise ValueError(f"missing frames in export ({len(missing)}): {', '.join(missing)}")

    out_frames: list[dict[str, Any]] = []
    lead_times: dict[str, float] = {}
    for frame in frames:
        key = frame_key(frame)
        live = [a for a in by_key[key].get("annotations", []) if not a.get("was_cancelled")]
        if len(live) > 1:
            raise ValueError(f"{key}: more than one annotation; keep one in Label Studio")
        results = live[0].get("result", []) if live else []
        if not results and not allow_empty:
            raise ValueError(f"{key}: no annotation (use --allow-empty if the frame has no one)")
        boxes = [convert_result(r, f"{key} box {i + 1}") for i, r in enumerate(results)]
        sizes = {(r["original_width"], r["original_height"]) for r in results}
        if len(sizes) > 1:
            raise ValueError(f"{key}: inconsistent image sizes {sorted(sizes)}")
        width, height = sizes.pop() if sizes else (None, None)
        out_frames.append(
            {
                "clip_id": frame["clip_id"],
                "file_name": frame["file_name"],
                "image_id": frame["image_id"],
                "width": width,
                "height": height,
                "ignore_regions_x": [],
                "ignore_regions_y": [],
                "boxes": boxes,
            }
        )
        if live and live[0].get("lead_time") is not None:
            lead_times[key] = float(live[0]["lead_time"])
    return {"source": {"tool": "label-studio"}, "frames": out_frames, "lead_times": lead_times}


def cmd_select(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text())["frames"]
    frames = select_frames(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(selection_bytes(frames))
    print(f"selected {len(frames)} frames from {len({f['clip_id'] for f in frames})} clips")
    print("clips: " + ", ".join(sorted({f["clip_id"] for f in frames})))
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    frames = load_selection(args.selection)
    sources = {frame_key(f): args.frames / f["clip_id"] / f["file_name"] for f in frames}
    missing = [key for key, path in sources.items() if not path.is_file()]
    if missing:
        raise ValueError(f"missing frame files: {', '.join(missing)}")
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    for f in frames:
        shutil.copyfile(sources[frame_key(f)], images / image_name(f))
    write_json(args.out / "tasks.json", build_tasks(frames))
    (args.out / "label_config.xml").write_text(LABEL_CONFIG)
    root = args.out.resolve()
    print(f"wrote {len(frames)} tasks, {len(frames)} images and label_config.xml in {args.out}")
    print("Start Label Studio with:")
    print("  export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true")
    print(f'  export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="{root}"')
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    frames = load_selection(args.selection)
    tasks = json.loads(args.export.read_text())
    if not isinstance(tasks, list):
        raise ValueError("export must be a Label Studio JSON export (a list of tasks)")
    document = convert_export(tasks, frames, allow_empty=args.allow_empty)
    write_json(args.out, document)
    boxes = sum(len(f["boxes"]) for f in document["frames"])
    print(f"wrote {args.out}: {len(document['frames'])} frames, {boxes} boxes")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select", help="write splits/manual_frames.json")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--out", type=Path, default=DEFAULT_SELECTION)
    p.set_defaults(func=cmd_select)
    p = sub.add_parser("prepare", help="write Label Studio tasks and config (local only)")
    p.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--frames", type=Path, default=DEFAULT_FRAMES)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("convert", help="convert a Label Studio export to gt_yoel.json")
    p.add_argument("export", type=Path)
    p.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--out", type=Path, default=DEFAULT_GT)
    p.add_argument("--allow-empty", action="store_true", help="allow frames without boxes")
    p.set_defaults(func=cmd_convert)
    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Labeling failed: {exc}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
