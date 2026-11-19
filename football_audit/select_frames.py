"""Select evaluation frames from the validation ZIP and write their official ground truth."""

import argparse
import http.client
import json
import re
import sys
import zlib
from collections import Counter
from pathlib import Path
from io import BufferedIOBase
from typing import Any
from zipfile import BadZipFile, ZipFile, ZipInfo

from .__main__ import ARCHIVE_SIZE, ARCHIVE_URL, LABEL_PATH, REVISION, read_label_bytes
from .remote import RangeReader

# Labels (~150 MB compressed) plus ~580 frames (~150 MB) with generous headroom.
SELECTION_BUDGET_BYTES = 512 * 1024 * 1024
MAX_FRAME_BYTES = 16 * 1024 * 1024
LOCAL_HEADER_SLACK_BYTES = 1024
FILE_NAME = re.compile(r"[0-9]{6}\.jpg")
DEFAULT_MANIFEST = Path("splits/eval_frames.json")
DEFAULT_OUT = Path("data/eval")
SELECTION_RULE = (
    "Per clip, candidates are images with is_labeled and has_labeled_person true, sorted by "
    "file_name. The clip's full frame range (all images, by position) is split into per_clip "
    "equal segments. For each segment centre in order, pick the nearest unpicked candidate "
    "(ties go to the earlier frame). A clip with fewer candidates than per_clip keeps all."
)
GT_CATEGORIES = {1: "player", 2: "goalkeeper", 3: "referee"}
EXCLUDED_NAMES = {4: "ball", 7: "other"}  # Pitch and camera rows carry no boxes.


def select_positions(total: int, candidates: list[int], per_clip: int) -> list[int]:
    """Pick candidate positions nearest to the centres of per_clip equal segments."""
    if len(candidates) <= per_clip:
        return sorted(candidates)
    remaining = sorted(candidates)
    picked = []
    for segment in range(per_clip):
        # Compare in units of 1/(2*per_clip) frame so the centres stay exact integers.
        centre = (2 * segment + 1) * total
        best = min(remaining, key=lambda p: (abs(p * 2 * per_clip - centre), p))
        remaining.remove(best)
        picked.append(best)
    return sorted(picked)


def select_frames_for_clip(
    label: dict[str, Any], per_clip: int
) -> tuple[list[dict[str, Any]], bool]:
    """Return the selected image rows and whether the clip had too few candidates."""
    images = sorted(label["images"], key=lambda row: row["file_name"])
    candidates = [
        i for i, row in enumerate(images) if row.get("is_labeled") and row.get("has_labeled_person")
    ]
    positions = select_positions(len(images), candidates, per_clip)
    return [images[p] for p in positions], len(candidates) < per_clip


def ground_truth_for_frame(
    clip_id: str, label: dict[str, Any], file_name: str
) -> tuple[dict[str, Any], Counter[str]]:
    """Official boxes (x1, y1, x2, y2) for players, goalkeepers and referees of one frame."""
    row = next(r for r in label["images"] if r["file_name"] == file_name)
    image_id = str(row["image_id"])
    boxes: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for note in label["annotations"]:
        if str(note.get("image_id")) != image_id:
            continue
        category = note.get("category_id")
        if category in GT_CATEGORIES:
            raw = note.get("bbox_image")
            if raw is None:
                raise ValueError(f"{clip_id}/{file_name}: track {note.get('track_id')} has no box")
            role = GT_CATEGORIES[category]
            stated = (note.get("attributes") or {}).get("role")
            if stated is not None and stated != role:
                raise ValueError(
                    f"{clip_id}/{file_name}: track {note.get('track_id')} has category "
                    f"{category} ({role}) but role {stated!r}"
                )
            boxes.append(
                {
                    "x1": raw["x"],
                    "y1": raw["y"],
                    "x2": raw["x"] + raw["w"],
                    "y2": raw["y"] + raw["h"],
                    "role": role,
                    "category_id": category,
                    "track_id": note.get("track_id"),
                }
            )
        elif category in EXCLUDED_NAMES:
            excluded[EXCLUDED_NAMES[category]] += 1
        elif note.get("bbox_image") is not None:
            excluded[f"unknown_category_{category}"] += 1
    record = {
        "clip_id": clip_id,
        "file_name": file_name,
        "image_id": image_id,
        "width": row.get("width"),
        "height": row.get("height"),
        "ignore_regions_x": row.get("ignore_regions_x", []),
        "ignore_regions_y": row.get("ignore_regions_y", []),
        "boxes": boxes,
    }
    return record, excluded


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_frame(path: Path, data: bytes) -> None:
    write_atomic(path, data)


def prefetch(source: BufferedIOBase, info: ZipInfo) -> None:
    """Fetch a member's local header and data in one request when the source is remote."""
    if isinstance(source, RangeReader):
        header = 30 + len(info.filename.encode()) + LOCAL_HEADER_SLACK_BYTES
        source.prefetch(info.header_offset, header + info.compress_size)


def manifest_bytes(per_clip: int, frames: list[dict[str, str]]) -> bytes:
    manifest = {
        "source": {"url": ARCHIVE_URL, "revision": REVISION, "archive_size": ARCHIVE_SIZE},
        "selection_rule": SELECTION_RULE,
        "per_clip": per_clip,
        "frames": sorted(frames, key=lambda f: (f["clip_id"], f["file_name"])),
    }
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def run(
    source: BufferedIOBase,
    archive: ZipFile,
    out: Path,
    manifest_path: Path,
    per_clip: int,
    manifest_only: bool,
) -> dict[str, Any]:
    members: dict[str, ZipInfo] = {}
    clips: dict[str, ZipInfo] = {}
    for info in archive.infolist():
        members[info.filename] = info
        if match := LABEL_PATH.fullmatch(info.filename):
            if match[1] in clips:
                raise ValueError(f"{match[1]}: duplicate label in archive")
            clips[match[1]] = info
    if not clips:
        raise ValueError("Expected SNGS-###/Labels-GameState.json entries in the validation ZIP")

    manifest_frames: list[dict[str, str]] = []
    ground_truth: list[dict[str, Any]] = []
    roles: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    short_clips: dict[str, int] = {}
    downloaded = skipped = 0
    for clip_id in sorted(clips):
        prefetch(source, clips[clip_id])
        try:
            label = json.loads(read_label_bytes(archive, clips[clip_id]))
            rows, short = select_frames_for_clip(label, per_clip)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{clip_id}: invalid label ({exc})") from exc
        if short:
            short_clips[clip_id] = len(rows)
        for row in rows:
            name = row["file_name"]
            if not FILE_NAME.fullmatch(name):
                raise ValueError(f"{clip_id}: unexpected file name {name!r}")
            manifest_frames.append(
                {"clip_id": clip_id, "file_name": name, "image_id": str(row["image_id"])}
            )
            if manifest_only:
                continue
            try:
                record, frame_excluded = ground_truth_for_frame(clip_id, label, name)
            except (KeyError, TypeError, StopIteration) as exc:
                raise ValueError(f"{clip_id}/{name}: invalid label ({exc!r})") from exc
            ground_truth.append(record)
            roles.update(box["role"] for box in record["boxes"])
            excluded.update(frame_excluded)
            frame_info = members.get(f"{clip_id}/img1/{name}")
            if frame_info is None:
                raise ValueError(f"{clip_id}: {name} is missing from the archive")
            if frame_info.file_size > MAX_FRAME_BYTES:
                raise ValueError(f"{clip_id}/{name}: frame exceeds the 16 MiB limit")
            target = out / "frames" / clip_id / name
            if target.is_file() and target.stat().st_size == frame_info.file_size:
                skipped += 1
                continue
            prefetch(source, frame_info)
            with archive.open(frame_info) as member:
                write_frame(target, member.read())
            downloaded += 1

    write_atomic(manifest_path, manifest_bytes(per_clip, manifest_frames))
    if not manifest_only:
        document = {"source": {"revision": REVISION}, "frames": ground_truth}
        write_atomic(out / "gt_official.json", (json.dumps(document, indent=1) + "\n").encode())
    return {
        "clips": len(clips),
        "frames_selected": len(manifest_frames),
        "boxes_per_role": dict(sorted(roles.items())),
        "excluded_annotations": dict(sorted(excluded.items())),
        "clips_with_fewer_than_per_clip": short_clips,
        "frames_downloaded": downloaded,
        "frames_already_present": skipped,
        "bytes_transferred": source.transferred if isinstance(source, RangeReader) else 0,
    }


def print_summary(summary: dict[str, Any], per_clip: int, manifest_only: bool) -> None:
    print(f"clips: {summary['clips']}")
    print(f"frames selected: {summary['frames_selected']}")
    if not manifest_only:
        print(f"boxes per role: {json.dumps(summary['boxes_per_role'])}")
        print(f"excluded annotations: {json.dumps(summary['excluded_annotations'])}")
        print(
            f"frames downloaded: {summary['frames_downloaded']}, "
            f"already present: {summary['frames_already_present']}"
        )
    short = summary["clips_with_fewer_than_per_clip"]
    print(f"clips with fewer than {per_clip} candidates: {json.dumps(short)}")
    print(f"bytes transferred: {summary['bytes_transferred']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="use an existing local ZIP")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="local-only output folder")
    parser.add_argument("--per-clip", type=int, default=10, help="frames per clip")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="tracked manifest")
    parser.add_argument(
        "--manifest-only", action="store_true", help="write only the manifest (no jpgs or boxes)"
    )
    args = parser.parse_args(argv)
    if args.per_clip < 1:
        parser.error("--per-clip must be at least 1")
    try:
        source: BufferedIOBase
        if args.archive:
            source = args.archive.open("rb")
        else:
            source = RangeReader(ARCHIVE_URL, ARCHIVE_SIZE, budget_bytes=SELECTION_BUDGET_BYTES)
        with source, ZipFile(source) as archive:
            summary = run(
                source, archive, args.out, args.manifest, args.per_clip, args.manifest_only
            )
    except (
        OSError,
        ValueError,
        BadZipFile,
        RuntimeError,
        zlib.error,
        EOFError,
        http.client.HTTPException,
    ) as exc:
        print(f"Selection failed: {exc}", file=sys.stderr)
        return 1
    print_summary(summary, args.per_clip, args.manifest_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
