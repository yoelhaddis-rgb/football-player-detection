"""Cross-check AP against pycocotools (optional ``eval`` extra).

pycocotools has no clean equivalent of our referee-ignore rule, so the check runs on a variant
without it: referee boxes are dropped from the ground truth and predictions are matched
normally (referee hits become false positives). The same variant is computed with our own code
and the two must agree within 0.005 for AP@0.5 and AP@[.5:.95].

    python -m football_audit.crosscheck --pred outputs/predictions/yolo11n.json
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any

from football_audit import evaluate

TOLERANCE = 0.005


def pycocotools_ap(frames: list[evaluate.FrameData]) -> tuple[float, float]:
    """Return (AP@0.5, AP@[.5:.95]) from pycocotools, targets only, no ignore handling."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ImportError("pycocotools is not installed. Run: pip install -e '.[eval]'") from exc

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    detections: list[dict[str, Any]] = []
    for image_id, frame in enumerate(frames, start=1):
        images.append({"id": image_id, "file_name": "/".join(frame.key)})
        for x1, y1, x2, y2 in frame.targets:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
        for score, (x1, y1, x2, y2) in frame.predictions:
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                }
            )
    if not detections:
        raise ValueError("no predictions to cross-check")
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        gt = COCO()
        gt.dataset = {"images": images, "annotations": annotations, "categories": [{"id": 1}]}
        gt.createIndex()
        dt = gt.loadRes(detections)
        coco_eval = COCOeval(gt, dt, "bbox")
        coco_eval.params.maxDets = [1, 10, 1000]  # do not cap detections per image
        coco_eval.evaluate()
        coco_eval.accumulate()
    # precision has shape [iou thresholds, recall points, classes, areas, max dets]; take
    # area "all" and the largest maxDets (1000), as summarize() would for its default.
    precision = coco_eval.eval["precision"][:, :, 0, 0, -1]
    return _mean(precision[0]), _mean(precision)


def _mean(values: Any) -> float:
    valid = values[values > -1]
    if valid.size == 0:
        raise ValueError("pycocotools found no valid precision values")
    return float(valid.mean())


def cross_check(frames: list[evaluate.FrameData]) -> dict[str, Any]:
    own = evaluate.evaluate_frames(frames, ignore_referees=False)
    coco_ap50, coco_ap = pycocotools_ap(frames)
    return {
        "variant": "no referee-ignore",
        "own_ap50": own["ap50"],
        "own_ap": own["ap"],
        "coco_ap50": coco_ap50,
        "coco_ap": coco_ap,
        "diff_ap50": own["ap50"] - coco_ap50,
        "diff_ap": own["ap"] - coco_ap,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pred", type=Path, nargs="+", required=True)
    parser.add_argument("--gt", type=Path)
    args = parser.parse_args(argv)
    status = 0
    try:
        gt_doc = json.loads((args.gt or evaluate.DEFAULT_GT).read_text())
        for path in args.pred:
            pred_doc = json.loads(path.read_text())
            frames = evaluate.prepare(gt_doc, pred_doc, allow_subset=args.gt is not None)
            result = cross_check(frames)
            print(f"{path.stem}: {json.dumps(result, sort_keys=True)}")
            if max(abs(result["diff_ap50"]), abs(result["diff_ap"])) > TOLERANCE:
                print(f"{path.stem}: difference exceeds {TOLERANCE}", file=sys.stderr)
                status = 1
    except (OSError, ValueError, ImportError) as exc:
        print(f"Cross-check failed: {exc}", file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
