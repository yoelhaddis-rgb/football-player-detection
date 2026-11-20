"""Categorise every false positive and false negative of a detector, automatically.

The matching is not re-implemented: it is ``evaluate.match_frame``, so TP, FP, FN and ignored
counts are identical to ``football_audit.evaluate`` at the same operating point (default conf 0.25,
IoU 0.5, flags ``--conf`` and ``--iou``). Predictions below the confidence cut do not exist here.

False negatives (a target without a kept matching prediction) get every applicable tag, in this
order; the primary category is the first tag that applies, ``other`` when none does:

1. ``poor_localisation``: a kept prediction that is *not* a TP (an FP or ignored box) has IoU in
   [0.1, iou) with the target, i.e. the detector tried this player but the box was off. A TP for a
   neighbouring player does not count; that situation shows up as ``occluded`` instead.
2. ``occluded``: IoU >= 0.3 with another ground-truth person box (target or referee), or at least
   50% of the target's area lies inside one other such box.
3. ``small``: box height < 50 px (the ``small`` bucket of ``evaluate.size_bucket``).
4. ``truncated``: the box touches the image border (within 2 px).

False positives (a kept prediction that is neither TP nor ignored) get every applicable tag, in
this order; the primary category is the first that applies, ``unexplained`` otherwise:

1. ``duplicate``: IoU >= iou with a target that is already matched (a second box on one player).
2. ``poor_localisation``: IoU in [0.1, iou) with some target.
3. ``near_referee``: IoU in [0.1, iou) with a referee (not enough to be ignored).
4. ``likely_off_pitch``: zero overlap with every ground-truth box and its bottom-centre lies
   farther than 10% of the frame width outside the convex hull of the bottom-centres of all
   ground-truth boxes in that frame. This is a heuristic for spectators, bench and staff, not a
   fact: ground truth only labels people on the pitch, so a frame without ground-truth people has
   no hull and nothing is tagged. ``unexplained`` may be an unlabelled person or a real false alarm.

Things that cannot be computed reliably (blur, camera cut, ...) are for the manual sample: 20 FP
and 20 FN of ``--sample-model``, stratified by primary category (proportional, at least one each
when present) and spread evenly over the sorted (clip, frame) list, with no randomness.

Outputs per model in ``<out-dir>/<model>/`` (``outputs/`` is gitignored): ``summary.json``,
``summary.md``, ``errors.json`` (every FP/FN), and with the ``viz`` extra (Pillow) overlay
examples in ``examples/`` and crops for the manual sample. Without Pillow the images are skipped.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .evaluate import (
    DEFAULT_GT,
    OPERATING_CONF,
    Box,
    FrameData,
    FrameMatch,
    iou,
    match_frame,
    prepare,
    size_bucket,
    write_json,
)

DEFAULT_OUT = Path("outputs/errors")
DEFAULT_FRAMES = Path("data/eval/frames")
FN_CATEGORIES = ("poor_localisation", "occluded", "small", "truncated", "other")
FP_CATEGORIES = (
    "duplicate",
    "poor_localisation",
    "near_referee",
    "likely_off_pitch",
    "unexplained",
)
MANUAL_CATEGORIES = (
    "blur",
    "camerawissel",
    "overlap",
    "klein_ver_weg",
    "publiek_bank",
    "scheidsrechter_of_staf",
    "labelfout",
    "slechte_box",
    "anders",
)
POOR_IOU_MIN = 0.1
OCCLUDED_IOU = 0.3
OCCLUDED_COVERED = 0.5
BORDER_PX = 2.0
OFF_PITCH_MARGIN = 0.1  # of the frame width
EXAMPLES_PER_CATEGORY = 4
SAMPLE_PER_KIND = 20

T = TypeVar("T")


@dataclass
class ErrorRecord:
    id: str
    kind: str  # "FP" | "FN"
    clip: str
    file_name: str
    frame_index: int
    box: Box
    score: float | None  # prediction score for an FP, None for an FN
    tags: list[str]
    primary: str
    height: float


@dataclass
class Analysis:
    frames: list[FrameData]
    matches: list[FrameMatch]
    records: list[ErrorRecord]
    conf: float
    iou: float
    tp: int
    ignored: int

    @property
    def fp(self) -> int:
        return sum(r.kind == "FP" for r in self.records)

    @property
    def fn(self) -> int:
        return sum(r.kind == "FN" for r in self.records)


Point = tuple[float, float]


def convex_hull(points: list[Point]) -> list[Point]:
    """Andrew's monotone chain; counter-clockwise, collinear points dropped."""
    unique = sorted(set(points))
    if len(unique) <= 2:
        return unique

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    halves: list[list[Point]] = []
    for sequence in (unique, unique[::-1]):
        half: list[Point] = []
        for point in sequence:
            while len(half) >= 2 and cross(half[-2], half[-1], point) <= 0:
                half.pop()
            half.append(point)
        halves.append(half[:-1])
    return halves[0] + halves[1]


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = (
        0.0
        if length == 0
        else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length))
    )
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def outside_expanded_hull(point: Point, points: list[Point], margin: float) -> bool:
    """True when ``point`` is more than ``margin`` away from the convex hull of ``points``.

    No reference points means no hull, so nothing is outside.
    """
    hull = convex_hull(points)
    if not hull:
        return False
    if len(hull) >= 3 and all(
        (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) >= 0
        for a, b in zip(hull, hull[1:] + hull[:1])
    ):
        return False  # inside (or on) the hull
    edges = list(zip(hull, hull[1:] + hull[:1])) if len(hull) > 1 else [(hull[0], hull[0])]
    return min(_segment_distance(point, a, b) for a, b in edges) > margin


def _covered(box: Box, other: Box) -> float:
    """Fraction of ``box``'s area inside ``other``."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return width * height / area


def _fn_tags(frame: FrameData, index: int, kept: list[Box], threshold: float) -> list[str]:
    box = frame.targets[index]
    tags: list[str] = []
    if any(POOR_IOU_MIN <= iou(p, box) < threshold for p in kept):
        tags.append("poor_localisation")
    others = [t for j, t in enumerate(frame.targets) if j != index] + frame.referees
    if any(iou(box, o) >= OCCLUDED_IOU or _covered(box, o) >= OCCLUDED_COVERED for o in others):
        tags.append("occluded")
    if size_bucket(box[3] - box[1]) == "small":
        tags.append("small")
    if (
        box[0] <= BORDER_PX
        or box[1] <= BORDER_PX
        or box[2] >= frame.width - BORDER_PX
        or box[3] >= frame.height - BORDER_PX
    ):
        tags.append("truncated")
    return tags


def _fp_tags(frame: FrameData, match: FrameMatch, box: Box, threshold: float) -> list[str]:
    tags: list[str] = []
    if any(
        iou(box, t) >= threshold and match.target_scores[j] is not None
        for j, t in enumerate(frame.targets)
    ):
        tags.append("duplicate")
    if any(POOR_IOU_MIN <= iou(box, t) < threshold for t in frame.targets):
        tags.append("poor_localisation")
    if any(POOR_IOU_MIN <= iou(box, r) < threshold for r in frame.referees):
        tags.append("near_referee")
    everyone = [*frame.targets, *frame.referees]
    if not any(iou(box, g) > 0 for g in everyone):
        reference = [((g[0] + g[2]) / 2, g[3]) for g in everyone]
        if outside_expanded_hull(
            ((box[0] + box[2]) / 2, box[3]), reference, OFF_PITCH_MARGIN * frame.width
        ):
            tags.append("likely_off_pitch")
    return tags


def analyse(
    frames: list[FrameData], conf: float = OPERATING_CONF, iou_threshold: float = 0.5
) -> Analysis:
    """Match every frame with ``evaluate.match_frame`` and categorise each FP and FN."""
    matches: list[FrameMatch] = []
    records: list[ErrorRecord] = []
    tp = ignored = 0
    counters = {"FP": 0, "FN": 0}

    def add(
        kind: str, frame: FrameData, index: int, box: Box, score: float | None, tags: list[str]
    ) -> None:
        counters[kind] += 1
        default = "other" if kind == "FN" else "unexplained"
        records.append(
            ErrorRecord(
                id=f"{kind}-{counters[kind]:05d}",
                kind=kind,
                clip=frame.key[0],
                file_name=frame.key[1],
                frame_index=index,
                box=box,
                score=score,
                tags=tags,
                primary=tags[0] if tags else default,
                height=box[3] - box[1],
            )
        )

    for index, frame in enumerate(frames):
        match = match_frame(frame, iou_threshold)
        matches.append(match)
        kept = [p for p in match.predictions if p.score >= conf]
        tp += sum(p.status == "tp" for p in kept)
        ignored += sum(p.status == "ignored" for p in kept)
        unmatched_boxes = [p.box for p in kept if p.status != "tp"]
        for j, score in enumerate(match.target_scores):
            if score is None or score < conf:
                add(
                    "FN",
                    frame,
                    index,
                    frame.targets[j],
                    None,
                    _fn_tags(frame, j, unmatched_boxes, iou_threshold),
                )
        for p in kept:
            if p.status == "fp":
                add(
                    "FP", frame, index, p.box, p.score, _fp_tags(frame, match, p.box, iou_threshold)
                )
    return Analysis(frames, matches, records, conf, iou_threshold, tp, ignored)


def _table(records: list[ErrorRecord], kind: str, categories: tuple[str, ...]) -> dict[str, Any]:
    mine = [r for r in records if r.kind == kind]
    result: dict[str, Any] = {}
    for name in categories:
        rows = [r for r in mine if r.primary == name]
        result[name] = {
            "count": len(rows),
            "share": len(rows) / len(mine) if mine else 0.0,
            "mean_height": round(sum(r.height for r in rows) / len(rows), 2) if rows else None,
        }
    tags = {
        name: sum(name in r.tags for r in mine)
        for name in categories
        if name not in ("other", "unexplained")
    }
    return {"total": len(mine), "categories": result, "tags": tags}


def summarise(analysis: Analysis) -> dict[str, Any]:
    return {
        "config": {"conf": analysis.conf, "iou": analysis.iou},
        "totals": {
            "tp": analysis.tp,
            "fp": analysis.fp,
            "fn": analysis.fn,
            "ignored": analysis.ignored,
        },
        "fp": _table(analysis.records, "FP", FP_CATEGORIES),
        "fn": _table(analysis.records, "FN", FN_CATEGORIES),
    }


def render_markdown(model: str, summary: dict[str, Any]) -> str:
    totals, config = summary["totals"], summary["config"]
    lines = [
        f"# Error analysis: {model}",
        "",
        f"Operating point conf {config['conf']}, IoU {config['iou']}: TP {totals['tp']}, "
        f"FP {totals['fp']}, FN {totals['fn']}, ignored {totals['ignored']}. "
        "Primary category = first matching rule (see README, section Analyse the errors). "
        "`likely_off_pitch` is a heuristic.",
    ]
    for kind, title in (("fn", "False negatives (missed targets)"), ("fp", "False positives")):
        part = summary[kind]
        lines += [
            "",
            f"## {title}",
            "",
            "| Category | Count | Share | Mean height (px) | Count incl. secondary tags |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, row in part["categories"].items():
            height = "n/a" if row["mean_height"] is None else f"{row['mean_height']:.1f}"
            tagged = part["tags"].get(name, "-")
            lines.append(f"| {name} | {row['count']} | {row['share']:.1%} | {height} | {tagged} |")
        lines.append(f"| total | {part['total']} | 100.0% | | |")
    return "\n".join(lines) + "\n"


def spread(items: list[T], k: int) -> list[T]:
    """k items evenly spread over the list (midpoints of k equal slices); all when k >= len."""
    if k <= 0:
        return []
    if k >= len(items):
        return list(items)
    return [items[(2 * i + 1) * len(items) // (2 * k)] for i in range(k)]


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` slots over categories: proportional, at least one each when present."""
    present = {name: n for name, n in counts.items() if n > 0}
    if sum(present.values()) <= total:
        return present
    if len(present) >= total:  # not even one each: the biggest categories, ties by given order
        order = sorted(present, key=lambda name: -present[name])
        return {name: 1 for name in order[:total]}
    size = sum(present.values())
    ideal = {name: total * n / size for name, n in present.items()}
    alloc = {name: min(present[name], max(1, math.floor(ideal[name]))) for name in present}
    while sum(alloc.values()) < total:
        name = max((n for n in present if alloc[n] < present[n]), key=lambda n: ideal[n] - alloc[n])
        alloc[name] += 1
    while sum(alloc.values()) > total:
        name = min((n for n in present if alloc[n] > 1), key=lambda n: ideal[n] - alloc[n])
        alloc[name] -= 1
    return alloc


def _order(records: list[ErrorRecord]) -> list[ErrorRecord]:
    return sorted(records, key=lambda r: (r.clip, r.file_name, r.id))


def choose_sample(records: list[ErrorRecord], per_kind: int = SAMPLE_PER_KIND) -> list[ErrorRecord]:
    """Deterministic stratified sample: ``per_kind`` FP and FN, FP first, in category order."""
    chosen: list[ErrorRecord] = []
    for kind, categories in (("FP", FP_CATEGORIES), ("FN", FN_CATEGORIES)):
        mine = [r for r in records if r.kind == kind]
        groups = {name: _order([r for r in mine if r.primary == name]) for name in categories}
        for name, n in allocate(
            {name: len(rows) for name, rows in groups.items()}, per_kind
        ).items():
            chosen.extend(spread(groups[name], n))
    return chosen


def record_json(record: ErrorRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "kind": record.kind,
        "clip_id": record.clip,
        "file_name": record.file_name,
        "box": [round(v, 2) for v in record.box],
        "score": None if record.score is None else round(record.score, 4),
        "tags": record.tags,
        "primary": record.primary,
        "height": round(record.height, 2),
    }


MANUAL_INSTRUCTIONS = """# Handmatig categoriseren van fouten

Dit zijn 40 fouten van model `{model}` (20 false positives en 20 false negatives), deterministisch
gekozen en evenredig verdeeld over de automatische categorieen. Open `manual_sample.json` en vul
per fout twee velden in:

- `manual_category`: precies een van de waarden hieronder.
- `note`: vrije tekst, mag leeg blijven.

Vul niets anders in. De afbeelding staat bij `crop` (een uitsnede, 3x ingezoomd waar mogelijk):
groen = gevonden doelwit, rood = gemist doelwit, grijs = scheidsrechter, blauw = goede detectie,
oranje = valse detectie. De fout zelf heeft de dikke rand.

Toegestane waarden voor `manual_category`:

| Waarde | Gebruik als |
| --- | --- |
| `blur` | het beeld is onscherp of bewegingsonscherp |
| `camerawissel` | het frame zit op of vlak bij een camerawissel of overgang |
| `overlap` | spelers staan voor of achter elkaar |
| `klein_ver_weg` | de speler is erg klein of ver weg |
| `publiek_bank` | de detectie is een toeschouwer of iemand op de bank |
| `scheidsrechter_of_staf` | het is een scheidsrechter, grensrechter of staflid |
| `labelfout` | de grondwaarheid klopt niet (ontbrekend of onjuist label) |
| `slechte_box` | de persoon is gevonden maar de box zit er duidelijk naast |
| `anders` | past in geen van bovenstaande (leg uit bij `note`) |

De velden `primary` en `tags` zijn de automatische categorieen en dienen ter vergelijking.
"""


def _write_images(
    analysis: Analysis,
    model_dir: Path,
    frames_dir: Path,
    per_category: int,
    sample: list[ErrorRecord],
) -> dict[str, str]:
    """Write example overlays and sample crops; return the crop path (relative) per sample id."""
    from . import error_images

    error_images.require_pillow()
    for kind in ("FP", "FN"):
        for name in FP_CATEGORIES if kind == "FP" else FN_CATEGORIES:
            rows = _order([r for r in analysis.records if r.kind == kind and r.primary == name])
            for n, record in enumerate(spread(rows, per_category), start=1):
                error_images.write_example(
                    frames_dir,
                    analysis,
                    record,
                    model_dir / "examples" / f"{kind.lower()}_{name}_{n}.jpg",
                )
    crops: dict[str, str] = {}
    for record in sample:
        relative = Path("manual_sample") / f"{record.id}.jpg"
        error_images.write_crop(frames_dir, analysis, record, model_dir / relative)
        crops[record.id] = str(relative)
    return crops


def manual_work_present(path: Path) -> bool:
    """True when an existing manual sample has any filled-in manual_category or note."""
    if not path.is_file():
        return False
    rows = json.loads(path.read_text())
    return any(
        isinstance(row, dict) and (row.get("manual_category") or row.get("note")) for row in rows
    )


def write_outputs(
    model: str,
    analysis: Analysis,
    model_dir: Path,
    sample_model: str,
    frames_dir: Path,
    images: bool,
    sample_size: int = SAMPLE_PER_KIND,
) -> list[str]:
    """Write all files for one model; return notes to show the user."""
    notes: list[str] = []
    summary = summarise(analysis)
    write_json(model_dir / "summary.json", {"model": model, **summary})
    (model_dir / "summary.md").write_text(render_markdown(model, summary))
    write_json(model_dir / "errors.json", [record_json(r) for r in analysis.records])
    sample = choose_sample(analysis.records, sample_size) if model == sample_model else []
    if sample and manual_work_present(model_dir / "manual_sample.json"):
        # Never overwrite hand-made categories: outputs/ is not in git, so there is no copy.
        notes.append(
            f"{model}: manual_sample.json already has manual categories; kept it unchanged "
            "(move it away to draw a new sample)"
        )
        sample = []
    crops: dict[str, str] = {}
    if images:
        try:
            crops = _write_images(analysis, model_dir, frames_dir, EXAMPLES_PER_CATEGORY, sample)
        except ImportError as exc:
            notes.append(f"{model}: images skipped ({exc})")
    if sample:
        rows = [
            {
                **record_json(r),
                "crop": crops.get(r.id),
                "manual_category": "",
                "note": "",
            }
            for r in sample
        ]
        write_json(model_dir / "manual_sample.json", rows)
        (model_dir / "manual_sample.md").write_text(MANUAL_INSTRUCTIONS.format(model=model))
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pred", type=Path, nargs="+", required=True, help="prediction file(s)")
    parser.add_argument(
        "--gt", type=Path, help=f"ground truth (default {DEFAULT_GT}); may be a subset"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--frames", type=Path, default=DEFAULT_FRAMES, help="frame images directory"
    )
    parser.add_argument("--conf", type=float, default=OPERATING_CONF)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--sample-model", default="yolo11m", help="model for the 40-error sample")
    parser.add_argument("--no-images", action="store_true", help="skip overlays and crops")
    args = parser.parse_args(argv)
    gt_path = args.gt or DEFAULT_GT
    try:
        gt_doc = json.loads(gt_path.read_text())
        for path in args.pred:
            frames = prepare(gt_doc, json.loads(path.read_text()), allow_subset=args.gt is not None)
            analysis = analyse(frames, args.conf, args.iou)
            model_dir = args.out_dir / path.stem
            notes = write_outputs(
                path.stem, analysis, model_dir, args.sample_model, args.frames, not args.no_images
            )
            print((model_dir / "summary.md").read_text())
            for note in notes:
                print(f"{note}; install Pillow with: pip install -e '.[viz]'", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"Error analysis failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
