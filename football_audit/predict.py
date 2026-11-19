"""Run a COCO-pretrained Ultralytics YOLO model on the evaluation frames (person class only).

Settings and why:

- imgsz=1280: far-away players are only a few pixels tall at 640, so a small input would hide
  them. Both models use the same size so the comparison stays fair.
- conf=0.05: deliberately low. The evaluation sweeps score thresholds and computes AP, so no
  detection may be cut here. Do not read these raw outputs as final detections.
- classes=[0]: COCO class 0 is "person". No fine-tuning happens.
- iou=0.7: the NMS overlap threshold, left at the Ultralytics default and recorded.
- max_det=300: the Ultralytics default cap per image, recorded.
- device: mps when available, otherwise cpu.

Ultralytics is an optional dependency (install the ``detect`` extra) and is imported only when a
model runs, so the rest of the package and its tests work without it.
"""

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("splits/eval_frames.json")
DEFAULT_FRAMES = Path("data/eval/frames")
DEFAULT_OUT = Path("outputs/predictions")
WEIGHTS_DIR = Path("weights")
PERSON_CLASSES = [0]
DEFAULT_IOU = 0.7  # Ultralytics default NMS IoU; recorded in the output.
DEFAULT_MAX_DET = 300  # Ultralytics default; recorded in the output.
MANIFEST_FIELDS = ("clip_id", "file_name", "image_id")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> tuple[list[dict[str, str]], str]:
    """Return the manifest frames in file order and the SHA-256 of the manifest file."""
    raw = path.read_bytes()
    frames = json.loads(raw)["frames"]
    for index, frame in enumerate(frames):
        for field in MANIFEST_FIELDS:
            if not isinstance(frame.get(field), str):
                raise ValueError(f"manifest frame {index} lacks string field {field!r}")
    return frames, hashlib.sha256(raw).hexdigest()


def frame_paths(frames: list[dict[str, str]], frames_dir: Path) -> list[Path]:
    """Resolve every manifest frame on disk, failing with the list of missing files."""
    paths = [frames_dir / f["clip_id"] / f["file_name"] for f in frames]
    missing = [f"{f['clip_id']}/{f['file_name']}" for f, p in zip(frames, paths) if not p.is_file()]
    if missing:
        shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        raise FileNotFoundError(
            f"{len(missing)} manifest frame(s) missing in {frames_dir}: {shown}"
        )
    return paths


def boxes_from_result(result: Any) -> list[dict[str, float]]:
    """Convert one Ultralytics-like result to pixel boxes (original image coordinates)."""
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = boxes.xyxy.tolist()
    scores = boxes.conf.tolist()
    if len(xyxy) != len(scores):
        raise ValueError(f"{len(xyxy)} boxes but {len(scores)} scores")
    return [
        {
            "x1": round(float(x1), 2),
            "y1": round(float(y1), 2),
            "x2": round(float(x2), 2),
            "y2": round(float(y2), 2),
            "score": float(score),
        }
        for (x1, y1, x2, y2), score in zip(xyxy, scores)
    ]


def timing_stats(seconds: list[float]) -> dict[str, Any]:
    """Summarise per-frame inference times (warm-up already excluded by the caller)."""
    if not seconds:
        raise ValueError("no timed frames")
    return {
        "total_seconds": round(sum(seconds), 3),
        "per_frame_mean_ms": round(statistics.fmean(seconds) * 1000, 3),
        "per_frame_median_ms": round(statistics.median(seconds) * 1000, 3),
        "warmup_excluded": True,
    }


def choose_device(requested: str, mps_available: bool) -> str:
    if requested != "auto":
        return requested
    return "mps" if mps_available else "cpu"


def config_record(
    weights: Path,
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    device: str,
    manifest_sha256: str,
    versions: dict[str, str],
) -> dict[str, Any]:
    return {
        "model_file": weights.name,
        "weights_sha256": sha256_file(weights),
        "versions": versions,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "classes": PERSON_CLASSES,
        "max_det": max_det,
        "device": device,
        "manifest_sha256": manifest_sha256,
        "half": False,
        "agnostic_nms": False,
        "augment": False,
        "timing_scope": "end-to-end per image: JPEG decode, letterbox, inference, NMS",
    }


def build_document(
    config: dict[str, Any],
    timing: dict[str, Any],
    frames: list[dict[str, str]],
    boxes: list[list[dict[str, float]]],
) -> dict[str, Any]:
    if len(frames) != len(boxes):
        raise ValueError(f"{len(frames)} frames but {len(boxes)} prediction sets")
    return {
        "config": config,
        "timing": timing,
        "frames": [
            {
                "clip_id": f["clip_id"],
                "file_name": f["file_name"],
                "image_id": f["image_id"],
                "boxes": b,
            }
            for f, b in zip(frames, boxes)
        ],
    }


def write_json_atomic(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(document, indent=1) + "\n")
    temporary.replace(path)


def run_prediction(
    weights: Path,
    manifest: Path,
    frames_dir: Path,
    out_dir: Path,
    infer: Callable[[Path], Any],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    device: str,
    versions: dict[str, str],
    limit: int | None = None,
) -> Path:
    """Run ``infer`` on each frame (one untimed warm-up first) and write the output JSON."""
    frames, manifest_sha256 = load_manifest(manifest)
    manifest_frames = len(frames)
    if limit is not None:
        frames = frames[:limit]
    paths = frame_paths(frames, frames_dir)
    config = config_record(
        weights,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        manifest_sha256=manifest_sha256,
        versions=versions,
    )
    config["limit"] = limit
    config["n_frames"] = len(frames)
    config["manifest_frames"] = manifest_frames
    infer(paths[0])  # Warm-up: first call pays one-off model and device setup costs.
    seconds: list[float] = []
    boxes: list[list[dict[str, float]]] = []
    for index, path in enumerate(paths, start=1):
        start = time.perf_counter()
        result = infer(path)
        seconds.append(time.perf_counter() - start)
        boxes.append(boxes_from_result(result))  # Convert now so images are not kept in memory.
        if index % 50 == 0 or index == len(paths):
            print(f"{weights.stem}: {index}/{len(paths)} frames", file=sys.stderr)
    document = build_document(config, timing_stats(seconds), frames, boxes)
    # Smoke runs get their own file so they can never replace a full run.
    suffix = "" if limit is None else f".limit{limit}"
    target = out_dir / f"{weights.stem}{suffix}.json"
    write_json_atomic(target, document)
    return target


def load_model(
    weights: Path, imgsz: int, conf: float, iou: float, max_det: int, device: str
) -> Any:
    """Import Ultralytics lazily and return (infer, versions, resolved device)."""
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("Ultralytics is not installed. Run: pip install -e '.[detect]'") from exc

    resolved = choose_device(device, torch.backends.mps.is_available())
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))  # Downloads into this path when the file is absent.

    def infer(path: Path) -> Any:
        return model.predict(
            str(path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=PERSON_CLASSES,
            device=resolved,
            half=False,
            agnostic_nms=False,
            augment=False,
            verbose=False,
        )[0]

    versions = {
        "ultralytics": str(ultralytics.__version__),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }
    return infer, versions, resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="weights name, e.g. yolo11n.pt")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--frames", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--device", default="auto", help="auto (mps if available, else cpu)")
    parser.add_argument("--limit", type=int, help="only the first N manifest frames (smoke test)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    weights = WEIGHTS_DIR / Path(args.model).name
    try:
        # Check the frames before loading (and possibly downloading) the model.
        frame_paths(load_manifest(args.manifest)[0][: args.limit], args.frames)
        infer, versions, device = load_model(
            weights, args.imgsz, args.conf, DEFAULT_IOU, DEFAULT_MAX_DET, args.device
        )
        target = run_prediction(
            weights,
            args.manifest,
            args.frames,
            args.out,
            infer,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=DEFAULT_IOU,
            max_det=DEFAULT_MAX_DET,
            device=device,
            versions=versions,
            limit=args.limit,
        )
    except (OSError, ValueError) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
