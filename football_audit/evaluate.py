"""Detection metrics for "player" detection, per model, with transparent matching rules.

Rules (implemented exactly as written here):

- Targets are ground-truth boxes with role ``player`` or ``goalkeeper``. Referee boxes are
  "ignore" boxes and never count as false negatives.
- IoU uses continuous pixel coordinates (no +1). A match needs IoU >= the threshold.
- Matching per frame, COCO style: predictions sorted by score descending; each takes the
  still-unmatched target with the highest IoU >= threshold. Predictions left over are then
  checked against referee boxes (IoU >= threshold) and against SoccerNet ignore regions
  (prediction centre inside a polygon). A hit makes the prediction *ignored*: neither TP nor
  FP. The rest are FP. Unmatched targets are FN. A prediction that could match both a player
  and a referee therefore goes to the player.
- Matching does not depend on the confidence cut: predictions with score >= c are a prefix of
  the sorted list, so one matching per IoU threshold serves every operating point and AP.
- Operating point: conf >= 0.25 at IoU 0.5 (TP, FP, FN, precision, recall, F1; precision is 0
  with no kept predictions). The conf that maximises F1 is reported too (ties: highest conf).
- AP@0.5 and AP@[0.5:0.95] (step 0.05): COCO 101-point interpolated precision, all frames
  pooled, ignored predictions removed first.
- Recall by target height (y2 - y1, px) at conf 0.25, IoU 0.5: small < 50, medium 50 <= h <= 100,
  large > 100.
- Inputs are validated: predictions need n_frames == manifest_frames, limit null and the same
  (clip_id, file_name) set as the ground truth. With ``allow_subset`` (CLI ``--gt``) only the
  ground-truth frames are evaluated, but all of them must be present in the predictions.

The core is standard library only; the pycocotools cross-check lives in ``crosscheck``.
"""

import argparse
import json
import sys
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GT = Path("data/eval/gt_official.json")
DEFAULT_OUT = Path("outputs/results")
OPERATING_CONF = 0.25
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
TARGET_ROLES = ("player", "goalkeeper")
KNOWN_ROLES = (*TARGET_ROLES, "referee")
SIZE_BUCKETS = ("small", "medium", "large")

Box = tuple[float, float, float, float]
Polygon = list[tuple[float, float]]


@dataclass
class FrameData:
    key: tuple[str, str]
    targets: list[Box]
    referees: list[Box]
    ignore_regions: list[Polygon]
    predictions: list[tuple[float, Box]]
    width: float = 1920.0
    height: float = 1080.0


@dataclass
class PredictionOutcome:
    """What matching decided for one prediction."""

    score: float
    box: Box
    status: str  # "tp" | "fp" | "ignored"
    target: int | None  # index into FrameData.targets when status is "tp"


@dataclass
class FrameMatch:
    """Per-frame matching result: predictions by score descending, plus per-target scores."""

    predictions: list[PredictionOutcome]
    target_scores: list[float | None]  # score of the matching prediction, None when unmatched


@dataclass
class Matching:
    """Result of matching all frames at one IoU threshold."""

    predictions: list[tuple[float, str]]  # (score, "tp" | "fp" | "ignored"), score descending
    targets: list[tuple[float, float | None]]  # (height, score of its matching prediction)


def iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _box(raw: Any, where: str) -> Box:
    try:
        values = tuple(float(raw[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where}: invalid box {raw!r}") from exc
    return values  # type: ignore[return-value]


def _polygons(frame: dict[str, Any], where: str) -> list[Polygon]:
    xs = frame.get("ignore_regions_x", [])
    ys = frame.get("ignore_regions_y", [])
    if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys):
        raise ValueError(f"{where}: unknown ignore region format")
    polygons: list[Polygon] = []
    for px, py in zip(xs, ys):
        ok = isinstance(px, list) and isinstance(py, list) and len(px) == len(py) and len(px) >= 3
        if not ok:
            raise ValueError(f"{where}: unknown ignore region format")
        try:
            polygons.append([(float(x), float(y)) for x, y in zip(px, py)])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: unknown ignore region format") from exc
    return polygons


def _inside(point: tuple[float, float], polygon: Polygon) -> bool:
    """Ray casting point-in-polygon test."""
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _key(frame: dict[str, Any], where: str) -> tuple[str, str]:
    clip, name = frame.get("clip_id"), frame.get("file_name")
    if not isinstance(clip, str) or not isinstance(name, str):
        raise ValueError(f"{where}: frame lacks clip_id or file_name")
    return clip, name


def _frame_size(frame: dict[str, Any], where: str, has_boxes: bool) -> tuple[float, float]:
    """Image size from the GT frame; only a frame without boxes may fall back to 1920x1080."""
    width, height = frame.get("width"), frame.get("height")
    if width and height:
        return float(width), float(height)
    if has_boxes:
        raise ValueError(f"{where}: frame has boxes but no width/height")
    return 1920.0, 1080.0


def prepare(
    gt_doc: dict[str, Any], pred_doc: dict[str, Any], allow_subset: bool = False
) -> list[FrameData]:
    """Validate the inputs and pair ground truth with predictions per frame."""
    config = pred_doc.get("config", {})
    pred_frames = pred_doc.get("frames", [])
    if config.get("limit") is not None:
        raise ValueError(f"predictions are a smoke run (limit={config['limit']}); need limit null")
    if not (config.get("n_frames") == config.get("manifest_frames") == len(pred_frames)):
        raise ValueError(
            f"n_frames {config.get('n_frames')} != manifest frames "
            f"{config.get('manifest_frames')} (or != {len(pred_frames)} frames in the file)"
        )
    predictions: dict[tuple[str, str], list[tuple[float, Box]]] = {}
    for frame in pred_frames:
        key = _key(frame, "prediction")
        if key in predictions:
            raise ValueError(f"duplicate prediction frame {key}")
        where = f"prediction {key[0]}/{key[1]}"
        found: list[tuple[float, Box]] = []
        for raw in frame.get("boxes", []):
            try:
                score = float(raw["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{where}: invalid box {raw!r}") from exc
            found.append((score, _box(raw, where)))
        predictions[key] = found

    frames: list[FrameData] = []
    seen: set[tuple[str, str]] = set()
    for frame in gt_doc.get("frames", []):
        key = _key(frame, "ground truth")
        if key in seen:
            raise ValueError(f"duplicate ground-truth frame {key}")
        seen.add(key)
        where = f"ground truth {key[0]}/{key[1]}"
        targets: list[Box] = []
        referees: list[Box] = []
        for raw in frame.get("boxes", []):
            role = raw.get("role")
            if role not in KNOWN_ROLES:
                raise ValueError(f"{where}: unknown role {role!r}")
            (targets if role in TARGET_ROLES else referees).append(_box(raw, where))
        frames.append(
            FrameData(
                key,
                targets,
                referees,
                _polygons(frame, where),
                predictions.get(key, []),
                *_frame_size(frame, where, has_boxes=bool(targets or referees)),
            )
        )

    missing = sorted(seen - predictions.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} ground-truth frame(s) missing from predictions: {missing[:5]}"
        )
    extra = sorted(predictions.keys() - seen)
    if extra and not allow_subset:
        raise ValueError(f"{len(extra)} prediction frame(s) not in the ground truth: {extra[:5]}")
    return frames


def match_frame(frame: FrameData, threshold: float, ignore_referees: bool = True) -> FrameMatch:
    """Match one frame at one IoU threshold (see the module docstring)."""
    taken: list[float | None] = [None] * len(frame.targets)
    outcomes: list[PredictionOutcome] = []
    for score, box in sorted(frame.predictions, key=lambda p: -p[0]):
        best, best_iou = -1, -1.0
        for index, target in enumerate(frame.targets):
            if taken[index] is not None:
                continue
            value = iou(box, target)
            if value >= threshold and value > best_iou:
                best, best_iou = index, value
        if best >= 0:
            taken[best] = score
            outcomes.append(PredictionOutcome(score, box, "tp", best))
            continue
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        ignored = ignore_referees and (
            any(iou(box, ref) >= threshold for ref in frame.referees)
            or any(_inside(centre, polygon) for polygon in frame.ignore_regions)
        )
        outcomes.append(PredictionOutcome(score, box, "ignored" if ignored else "fp", None))
    return FrameMatch(outcomes, taken)


def match_all(frames: list[FrameData], threshold: float, ignore_referees: bool = True) -> Matching:
    """Match every frame at one IoU threshold (see the module docstring)."""
    pooled: list[tuple[float, str]] = []
    targets: list[tuple[float, float | None]] = []
    for frame in frames:
        result = match_frame(frame, threshold, ignore_referees)
        pooled.extend((p.score, p.status) for p in result.predictions)
        targets.extend((t[3] - t[1], result.target_scores[i]) for i, t in enumerate(frame.targets))
    pooled.sort(key=lambda p: -p[0])  # stable: ties keep frame order
    return Matching(pooled, targets)


def _rates(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def counts_at(matching: Matching, conf: float) -> dict[str, Any]:
    kept = [status for score, status in matching.predictions if score >= conf]
    tp, fp, ignored = kept.count("tp"), kept.count("fp"), kept.count("ignored")
    fn = len(matching.targets) - tp
    return {"conf": conf, "tp": tp, "fp": fp, "fn": fn, "ignored": ignored, **_rates(tp, fp, fn)}


def best_f1(matching: Matching) -> dict[str, Any]:
    """Counts at the conf that maximises F1 (ties: highest conf); conf None without predictions."""
    best_conf: float | None = None
    best_value = -1.0
    tp = fp = 0
    n_targets = len(matching.targets)
    preds = matching.predictions
    for index, (score, status) in enumerate(preds):
        tp += status == "tp"
        fp += status == "fp"
        if index + 1 < len(preds) and preds[index + 1][0] == score:
            continue  # evaluate only after all predictions sharing this score
        value = _rates(tp, fp, n_targets - tp)["f1"]
        if value > best_value:
            best_value, best_conf = value, score
    if best_conf is None:
        return {
            "conf": None,
            "tp": 0,
            "fp": 0,
            "fn": n_targets,
            "ignored": 0,
            **_rates(0, 0, n_targets),
        }
    return counts_at(matching, best_conf)


def average_precision(matching: Matching) -> float:
    """COCO 101-point interpolated AP over the pooled, ignore-filtered predictions."""
    n_targets = len(matching.targets)
    if n_targets == 0:
        raise ValueError("no target boxes in the ground truth")
    recalls: list[float] = []
    precisions: list[float] = []
    tp = fp = 0
    for _, status in matching.predictions:
        if status == "ignored":
            continue
        tp += status == "tp"
        fp += status == "fp"
        recalls.append(tp / n_targets)
        precisions.append(tp / (tp + fp))
    for i in range(len(precisions) - 2, -1, -1):  # monotone envelope
        precisions[i] = max(precisions[i], precisions[i + 1])
    total = 0.0
    for step in range(101):
        index = bisect_left(recalls, step / 100)
        total += precisions[index] if index < len(precisions) else 0.0
    return total / 101


def size_bucket(height: float) -> str:
    return "small" if height < 50 else "medium" if height <= 100 else "large"


def size_recall(matching: Matching, conf: float) -> dict[str, dict[str, Any]]:
    stats = {name: {"n": 0, "tp": 0} for name in SIZE_BUCKETS}
    for height, score in matching.targets:
        name = size_bucket(height)
        stats[name]["n"] += 1
        stats[name]["tp"] += score is not None and score >= conf
    return {name: {**s, "recall": s["tp"] / s["n"] if s["n"] else 0.0} for name, s in stats.items()}


def evaluate_frames(frames: list[FrameData], ignore_referees: bool = True) -> dict[str, Any]:
    at_half = match_all(frames, 0.5, ignore_referees)
    aps = [average_precision(match_all(frames, t, ignore_referees)) for t in IOU_THRESHOLDS]
    return {
        "n_frames": len(frames),
        "n_targets": len(at_half.targets),
        "n_referees": sum(len(f.referees) for f in frames),
        "ignore_referees": ignore_referees,
        "operating_point": counts_at(at_half, OPERATING_CONF),
        "best_f1": best_f1(at_half),
        "ap50": aps[0],
        "ap": sum(aps) / len(aps),
        "size_recall": size_recall(at_half, OPERATING_CONF),
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(results: dict[str, dict[str, Any]], gt_path: Path) -> str:
    lines = [
        "# Detection results (player + goalkeeper targets)",
        "",
        f"Ground truth: `{gt_path}`. Rules: see README, section Evaluate the detectors.",
        "",
        "| Model | Frames | Targets | AP@0.5 | AP@[.5:.95] |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model, r in results.items():
        lines.append(
            f"| {model} | {r['n_frames']} | {r['n_targets']} | {_fmt(r['ap50'])} | {_fmt(r['ap'])} |"
        )
    lines += [
        "",
        "| Model | Point | Conf | TP | FP | FN | Ignored | Precision | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, r in results.items():
        for label, key in (("operating", "operating_point"), ("best F1", "best_f1")):
            p = r[key]
            conf = "n/a" if p["conf"] is None else f"{p['conf']:.4f}"
            lines.append(
                f"| {model} | {label} | {conf} | {p['tp']} | {p['fp']} | {p['fn']} | {p['ignored']} "
                f"| {_fmt(p['precision'])} | {_fmt(p['recall'])} | {_fmt(p['f1'])} |"
            )
    lines += [
        "",
        "Recall by target height at conf 0.25, IoU 0.5 (small < 50 px, medium 50-100 incl., large > 100):",
        "",
        "| Model | Small (n) | Small recall | Medium (n) | Medium recall | Large (n) | Large recall |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, r in results.items():
        s = r["size_recall"]
        cells = " | ".join(f"{s[b]['n']} | {_fmt(s[b]['recall'])}" for b in SIZE_BUCKETS)
        lines.append(f"| {model} | {cells} |")
    checked = {m: r["crosscheck"] for m, r in results.items() if "crosscheck" in r}
    if checked:
        lines += [
            "",
            "Cross-check without referee-ignore (referee boxes removed, own code vs pycocotools):",
            "",
            "| Model | AP@0.5 own | AP@0.5 pycocotools | diff | AP@[.5:.95] own | pycocotools | diff |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for model, c in checked.items():
            lines.append(
                f"| {model} | {_fmt(c['own_ap50'])} | {_fmt(c['coco_ap50'])} | {c['diff_ap50']:+.5f} "
                f"| {_fmt(c['own_ap'])} | {_fmt(c['coco_ap'])} | {c['diff_ap']:+.5f} |"
            )
    return "\n".join(lines) + "\n"


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pred", type=Path, nargs="+", required=True, help="prediction file(s)")
    parser.add_argument(
        "--gt",
        type=Path,
        help=f"ground truth (default {DEFAULT_GT}); an explicit --gt may be a subset of the frames",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--crosscheck", action="store_true", help="also run pycocotools (eval extra)"
    )
    args = parser.parse_args(argv)
    gt_path = args.gt or DEFAULT_GT
    exceeded: list[str] = []
    try:
        gt_doc = json.loads(gt_path.read_text())
        results: dict[str, dict[str, Any]] = {}
        for path in args.pred:
            frames = prepare(gt_doc, json.loads(path.read_text()), allow_subset=args.gt is not None)
            result = evaluate_frames(frames)
            result["model"] = path.stem
            if args.crosscheck:
                try:
                    from football_audit import crosscheck

                    check = crosscheck.cross_check(frames)
                except ImportError as exc:
                    raise ValueError(
                        f"cross-check needs pycocotools: pip install -e '.[eval]' ({exc})"
                    ) from exc
                result["crosscheck"] = check
                if max(abs(check["diff_ap50"]), abs(check["diff_ap"])) > crosscheck.TOLERANCE:
                    exceeded.append(path.stem)
            results[path.stem] = result
            write_json(args.out_dir / f"metrics_{path.stem}.json", result)
    except (OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    table = render_markdown(results, gt_path)
    (args.out_dir / "results.md").write_text(table)
    print(table)
    if exceeded:
        print(
            f"Cross-check difference exceeds tolerance for: {', '.join(exceeded)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
