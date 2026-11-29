"""Render the README example: YOLO11m person detections on one freely licensed photo.

Needs the optional extras: ``pip install -e '.[detect,viz]'``. The photo is not stored in git
under its original size; see the README for its source and licence.

    python scripts/render_example.py --image photo.jpg --out docs/img/detection-example.jpg
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

IMGSZ = 1280  # same as the audit: far-away players are tiny at 640
CONF = 0.25  # the audit's reference threshold
MAX_WIDTH = 1600
BOX_COLOUR = (255, 140, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/img/detection-example.jpg"))
    parser.add_argument("--model", default="weights/yolo11m.pt")
    args = parser.parse_args()

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    result = model.predict(str(args.image), imgsz=IMGSZ, conf=CONF, classes=[0], verbose=False)[0]

    image = Image.open(args.image).convert("RGB")
    scale = min(1.0, MAX_WIDTH / image.width)
    if scale < 1.0:
        image = image.resize((MAX_WIDTH, round(image.height * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    boxes = result.boxes.xyxy.tolist()
    for x1, y1, x2, y2 in boxes:
        draw.rectangle(
            (x1 * scale, y1 * scale, x2 * scale, y2 * scale), outline=BOX_COLOUR, width=3
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out, quality=80, optimize=True)
    print(f"{len(boxes)} person boxes (conf >= {CONF}, imgsz {IMGSZ}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
