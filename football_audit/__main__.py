"""List SoccerNet validation clips and optionally describe one label."""

import argparse
import http.client
import json
import re
import sys
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZipInfo

from .remote import RangeReader

REVISION = "ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9"
ARCHIVE_URL = f"https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/{REVISION}/valid.zip"
ARCHIVE_SIZE = 11_169_497_921
LABEL_PATH = re.compile(r"(SNGS-[0-9]{3})/Labels-GameState\.json")
MAX_LABEL_BYTES = 128 * 1024 * 1024
LABEL_READ_CHUNK_BYTES = 1024 * 1024


def read_label_bytes(archive: ZipFile, info: ZipInfo, max_bytes: int = MAX_LABEL_BYTES) -> bytes:
    """Read one label with a decompressed-size cap and bounded chunks."""
    if info.file_size > max_bytes:
        raise ValueError(f"Label exceeds the {max_bytes // (1024 * 1024)} MiB inspection limit")

    chunks = bytearray()
    with archive.open(info) as member:
        while True:
            remaining = max_bytes + 1 - len(chunks)
            if remaining <= 0:
                raise ValueError(
                    f"Label exceeds the {max_bytes // (1024 * 1024)} MiB inspection limit"
                )
            chunk = member.read(min(LABEL_READ_CHUNK_BYTES, remaining))
            if not chunk:
                return bytes(chunks)
            chunks.extend(chunk)


def describe_label(archive: ZipFile, info: ZipInfo, clip: str) -> dict[str, object]:
    try:
        data = json.loads(read_label_bytes(archive, info))
        images, annotations, categories = (data[k] for k in ("images", "annotations", "categories"))
        if not all(isinstance(rows, list) for rows in (images, annotations, categories)):
            raise ValueError("expected lists of images, annotations and categories")
        return {
            "clip_id": clip,
            "top_level_keys": sorted(data),
            "image_count": len(images),
            "annotation_count": len(annotations),
            "image_fields": sorted({k for row in images for k in row.keys()}),
            "annotation_fields": sorted({k for row in annotations for k in row.keys()}),
            "categories": [{"id": row["id"], "name": row["name"]} for row in categories],
            "roles": sorted(
                {
                    role
                    for row in annotations
                    if isinstance(role := (row.get("attributes") or {}).get("role"), str)
                }
            ),
        }
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"{clip}: invalid label ({exc})") from exc


def inventory(archive: ZipFile, clip: str | None) -> dict[str, object]:
    labels = {}
    for member in archive.infolist():
        if match := LABEL_PATH.fullmatch(member.filename):
            clip_id = match[1]
            if clip_id in labels:
                raise ValueError(f"{clip_id}: duplicate label in archive")
            labels[clip_id] = member
    if not labels:
        raise ValueError("Expected SNGS-###/Labels-GameState.json entries in the validation ZIP")
    result: dict[str, object] = {"clip_count": len(labels), "clip_ids": sorted(labels)}
    if clip is not None:
        if clip not in labels:
            raise ValueError(f"Unknown clip {clip}. Run without --clip to list the available IDs.")
        result["label"] = describe_label(archive, labels[clip], clip)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="use an existing local ZIP")
    parser.add_argument("--clip", help="inspect one clip's official label (for example SNGS-033)")
    args = parser.parse_args()
    try:
        source = args.archive.open("rb") if args.archive else RangeReader(ARCHIVE_URL, ARCHIVE_SIZE)
        with source, ZipFile(source) as archive:
            result = inventory(archive, args.clip)
    except (
        OSError,
        ValueError,
        BadZipFile,
        RuntimeError,
        zlib.error,
        EOFError,
        http.client.HTTPException,
    ) as exc:
        print(f"Inventory failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
