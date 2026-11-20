<img src="assets/icon.svg" width="64" height="64" alt="">

# Forward Football detection audit

Start here to see which clips and labels are available for the audit. The inventory reads the table of contents of SoccerNet’s GSR-2025 validation ZIP and prints the clip IDs in order. Asking for one clip also prints a summary of its official label. Both commands keep the data in memory.

## Run the inventory

From the repository root, use Python 3.11 or newer. The CLI uses only the Python standard library.

```sh
python3 -m football_audit
python3 -m football_audit --clip SNGS-033
```

The first command returns 58 IDs under `clip_ids`. The second adds a `label` section. To inspect an existing local copy offline, pass `--archive data/valid.zip` to either command.

The source is `valid.zip` (11,169,497,921 bytes) at revision `ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9`. The CLI asks the server for exact byte ranges. Listing uses about 4.4 MB of ZIP directory information. Selecting `SNGS-033` adds about 2.5 MB of compressed label data. The reader checks the response range and archive size before reading each body. It stops if the host ignores the range or a run would exceed 32 MiB. [Pinned dataset files](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/tree/ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9)

## Select the evaluation frames

```sh
python3 -m football_audit.select_frames
python3 -m football_audit.select_frames --manifest-only
```

This picks 10 frames from each of the 58 clips (about 580) and writes their official player, goalkeeper and referee boxes. The tracked file `splits/eval_frames.json` holds only the source revision, the rule, and sorted clip, file name and image IDs. Running it twice gives identical bytes. `--manifest-only` needs the labels (about 150 MB of compressed data) but no frames. A full run also downloads about 150 MB of frames into the ignored `data/eval/frames/` and writes `data/eval/gt_official.json` (boxes as `x1, y1, x2, y2`, plus image size and ignore regions). Balls and other objects are left out and counted in the summary. Frames already on disk with the right size are not fetched again. Use `--archive data/valid.zip` to read a local copy.

The rule has no randomness. Candidates are frames with `is_labeled` and `has_labeled_person` true. Each clip's full frame range is split into 10 equal segments, and each segment centre takes the nearest unused candidate (the earlier frame on a tie). A clip with fewer candidates keeps all of them and is listed in the summary. The remote reader may transfer up to 512 MiB for this command and fetches each label and frame in one range request.

## Run the pretrained detectors

This runs COCO-pretrained YOLO11n and YOLO11m, without fine-tuning, on the 580 manifest frames and keeps only the "person" class. Ultralytics is optional and licensed AGPL-3.0, so it sits in the `detect` extra and the core package does not need it. Download the frames first (see above).

```sh
python -m pip install -e '.[detect]'
python -m football_audit.predict --model yolo11n.pt --limit 2   # quick smoke test, writes yolo11n.limit2.json
python -m football_audit.predict --model yolo11n.pt
python -m football_audit.predict --model yolo11m.pt
```

Weights download into the ignored `weights/` on first use. Each run writes `outputs/predictions/<model>.json` with the configuration (weights SHA-256, library versions, settings, device, manifest SHA-256), the timing (total, mean and median per frame, warm-up excluded; measured end to end per image: JPEG decode, letterbox, inference and NMS, so not model-only latency) and boxes (`x1, y1, x2, y2, score`) in pixels of the original 1920x1080 frame, in manifest order. Frames without detections stay in the file with an empty list. A missing frame stops the run before any inference.

| Setting | Value | Why |
| --- | --- | --- |
| `imgsz` | 1280 | Distant players are small and would vanish at 640. Same for both models. |
| `conf` | 0.05 | Deliberately low. The evaluation sweeps thresholds and computes AP, so no detection may be cut here. |
| `classes` | `[0]` | COCO "person" only. |
| `iou` (NMS) | 0.7 | Ultralytics default, recorded. |
| `max_det` | 300 | Ultralytics default, recorded. |
| device | `mps` if available, else `cpu` | Override with `--device`. |

## Evaluate the detectors

```sh
python -m football_audit.evaluate --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json
python -m pip install -e '.[eval]'   # pinned pycocotools + numpy, only for the cross-check
python -m football_audit.evaluate --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json --crosscheck
python -m football_audit.evaluate --gt data/manual/gt_yoel.json --pred outputs/predictions/yolo11n.json --out-dir outputs/results/yoel
```

This writes `outputs/results/metrics_<model>.json` and a combined table `outputs/results/results.md` (both ignored by git). The default ground truth is `data/eval/gt_official.json`. An explicit `--gt` may cover fewer frames (for example the 30 manual ones); only those frames are scored and all must be in the predictions. Use a separate `--out-dir` so the official results stay put.

The rules, exactly:

- Targets are player and goalkeeper boxes. Referees are ignore boxes: they are never false negatives.
- IoU uses continuous pixel coordinates (no +1) and a match needs IoU >= 0.5 (AP also uses 0.55 to 0.95).
- Per frame, predictions sorted by score descending each take the unmatched target with the highest IoU (COCO style). Unmatched predictions that overlap a referee (IoU >= threshold) or whose centre lies in a SoccerNet ignore region are ignored: neither TP nor FP. A prediction that could match a player and a referee goes to the player. The rest are FP, unmatched targets FN. Ignore regions are empty in the current data; an unknown region format stops the run.
- Operating point conf 0.25 and the conf that maximises F1 (ties: highest conf) report TP, FP, FN, precision, recall, F1 and the number of ignored predictions.
- AP@0.5 and AP@[0.5:0.95] use COCO 101-point interpolated precision over all frames pooled (ignored predictions removed).
- Recall by box height at conf 0.25, IoU 0.5: small < 50 px, medium 50 ≤ h ≤ 100, large > 100.
- Inputs must have `n_frames` equal to the manifest frames, `limit` null, and the same (clip_id, file_name) frames as the ground truth, otherwise the run fails with a message.

The `--crosscheck` option (also `python -m football_audit.crosscheck`) compares AP with pycocotools on a variant without referee-ignore: referee boxes and ignore regions are not used and predictions are matched normally. Our own code computes the same variant; both numbers must agree within 0.005, otherwise the command exits with status 1. The core evaluator needs only the standard library; the pycocotools tests skip when it is absent.

## Analyse the errors

```sh
python -m pip install -e '.[viz]'   # pinned Pillow, only for the overlay images
python -m football_audit.errors --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json
```

Every false positive (FP) and false negative (FN) at the operating point (`--conf 0.25`, `--iou 0.5`) gets a category. The matching is `evaluate.match_frame`, the same code as `football_audit.evaluate`, so TP, FP, FN and ignored counts are identical to the results table; the category counts add up to those totals. Output goes to `outputs/errors/<model>/` (ignored by git): `summary.json` and `summary.md` (counts, share of all FP or FN, mean box height per category), `errors.json` (every FP/FN with frame, box, score, tags and primary category), `examples/` and, for the sample model only, `manual_sample.json` and `manual_sample.md`.

Each error gets all tags that apply, plus one primary category: the first match in the order below.

| FN (missed target) | Rule |
| --- | --- |
| `poor_localisation` | a prediction with score >= conf has IoU in [0.1, 0.5) with the target (only predictions that are not a TP; a TP for a neighbouring player does not count) |
| `occluded` | IoU >= 0.3 with another ground-truth person box (target or referee), or >= 50% of its area lies inside one |
| `small` | height < 50 px (same bucket as the recall table) |
| `truncated` | the box touches the image border (within 2 px) |
| `other` | none of the above |

| FP | Rule |
| --- | --- |
| `duplicate` | IoU >= 0.5 with a target that is already matched (a second box on one player) |
| `poor_localisation` | IoU in [0.1, 0.5) with some target |
| `near_referee` | IoU in [0.1, 0.5) with a referee (not enough to be ignored) |
| `likely_off_pitch` | no overlap with any ground-truth box and its bottom-centre is more than 10% of the frame width outside the convex hull of all ground-truth bottom-centres in that frame |
| `unexplained` | everything else: an unlabelled person or a real false alarm |

`likely_off_pitch` is a heuristic for spectators, bench and staff, not a fact. It uses the labelled people as the pitch area, so it does not fire in a frame without labelled people. The 10% margin is generous: in a checked example (SNGS-028, frame 000188) a spectator in the stands just above the advertising boards landed in `unexplained`, so `unexplained` also contains spectators and the off-pitch count is a lower bound. The manual sample measures how often this happens. A filled-in `manual_sample.json` is never overwritten by a rerun. Blur, camera cuts and similar things cannot be computed reliably; that is what the manual sample is for.

Examples (needs the `viz` extra; without Pillow they are skipped with a message): per primary category up to 4 images `examples/<fp|fn>_<category>_<n>.jpg`, chosen without randomness by spreading evenly over the clip/frame order. Each shows the full frame at 1280 px wide with all ground truth (green = matched target, red = missed target, grey = referee) and predictions (blue = TP, orange = FP), and below it a crop around the error at up to 3x. Frames come from `--frames` (default `data/eval/frames`).

Manual sample: `--sample-model` (default `yolo11m`) gets `manual_sample.json` with 20 FP and 20 FN, stratified so each primary category is represented in proportion (at least one each when present) and spread evenly over the clip/frame order. Each row has `id`, frame, `box`, `primary`, `tags`, `crop` (image path) and empty `manual_category` and `note` fields that you fill in; `manual_sample.md` (Dutch) lists the allowed categories.

## Label frames yourself

For the manual comparison, 30 frames (10 clips, 3 frames each) are chosen by a fixed rule and listed in `splits/manual_frames.json`. You label them in Label Studio without seeing the official boxes, then convert the export to the same schema as `gt_official.json`.

```sh
python3 -m football_audit.labeling select    # writes splits/manual_frames.json
python3 -m football_audit.labeling prepare   # local tasks, images and label config in data/manual
python3 -m football_audit.labeling convert data/manual/export.json
```

Label Studio is installed separately and is not a dependency of the package. The step-by-step instructions (in Dutch) are in the [labeling guide](docs/labeling-guide.md).

## Read a label summary

Each clip has a file named `SNGS-###/Labels-GameState.json`. Its layout resembles COCO, a common object-detection format. In the checked clip, `SNGS-033`, the CLI found the following structure.

| Section | What it tells you |
| --- | --- |
| `images` | 750 frame records. Each has an `image_id` and labeling flags such as `is_labeled` and `has_labeled_person`. |
| `annotations` | 9,427 records. `image_id` links a record to its frame. `category_id` links it to a category. A detection can have an image-space box in `bbox_image`. |
| `categories` | The category map is 1 = player, 2 = goalkeeper, 3 = referee, 4 = ball, 5 = pitch, 6 = camera, 7 = other. |
| `roles` in the summary | The distinct values found in `annotations[].attributes.role` are ball, goalkeeper, player and referee. Some records have no role. |

Field names are collected across the selected label, so a field can appear in the summary even when individual records omit it.

## How the inventory fits the audit

Plan B uses the 58 validation clips. Later tickets select about 10 frames with official labels per clip (roughly 580 frames total), compare 30 user-labeled frames against official annotations, and run pretrained YOLO11n and YOLO11m. FBB-87 supplies the clip list and the label structure those steps need.

## Data use and local files

SoccerNet lists this dataset under GPL-3.0 on its dataset card. SoccerNet also publishes access conditions for protected broadcast content, including an NDA for gated datasets. Follow the terms for the material you use. [Dataset card](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/blob/ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9/README.md) · [SoccerNet data access](https://www.soccer-net.org/data)

Keep source media, ZIPs, official and user labels, and extracted frames in the ignored `data/` directory. Store model weights in `weights/` and predictions and overlays in `outputs/`. These files stay on your machine, including when sharing issues or PRs. The repository contains code, documentation and tests that generate tiny synthetic data.

CI also checks tracked files for common image, video, label and model formats, protected output folders, and files larger than 100 MiB. Normal JSON configuration remains trackable; official `Labels-GameState.json` files are ignored by name.

## Verify a change

The tests run offline. Install the development tools once in a virtual environment to also check formatting, types and packaging.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,eval,viz]'   # '.[dev]' alone also works; pycocotools and Pillow tests skip
python -m unittest discover -s tests -v
python -m football_audit.artifact_guard
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pip wheel --no-deps . --wheel-dir dist
```

The [project workflow](docs/sdlc.md) describes the checks and review steps for each ticket.
