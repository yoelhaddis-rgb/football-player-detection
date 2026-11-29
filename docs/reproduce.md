# How to reproduce the audit

This page lists every step with the exact commands. For the story and the results, read the [README](../README.md).

You need Python 3.11 or newer. All commands run from the root of the repository.

## 1. Look inside the dataset

```sh
python3 -m football_audit
python3 -m football_audit --clip SNGS-033
```

The first command prints the IDs of the 58 clips. The second also prints what one clip's label file looks like. If you already have the zip on disk, add `--archive data/valid.zip`.

The source is one zip file, `valid.zip` (about 11 GB), pinned to revision `ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9`. The tool does not download it. It asks the server only for the pieces it needs (an HTTP "range request"):

- The list of files in the zip is about 4.4 MB.
- The labels of one clip are about 2.5 MB.

The tool stops if the server sends the whole file anyway, or if one run would download more than 32 MiB. [Pinned dataset files](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/tree/ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9)

## 2. Pick the test images

```sh
python3 -m football_audit.select_frames
python3 -m football_audit.select_frames --manifest-only
```

This picks 10 images from each of the 58 clips, about 580 in total.

- The file `splits/eval_frames.json` is saved in git. It holds the dataset revision, the picking rule and the clip and file names. Running the command twice gives exactly the same file.
- `--manifest-only` only writes that file. It needs the labels (about 150 MB) but no images.
- A full run also downloads about 150 MB of images to `data/eval/frames/`. It writes the official boxes to `data/eval/gt_official.json`. Both stay on your computer and are not in git.
- Use `--archive data/valid.zip` to read a local copy of the zip.

**The picking rule has no randomness.** Only images that have a labelled person can be picked. The clip is cut into 10 equal parts. In each part, the tool takes the unused image closest to the middle. If two are equally close, it takes the earlier one. A clip with fewer than 10 usable images keeps all of them.

## 3. Run the two models

I use two ready-made models (YOLO11n and YOLO11m) without extra training. They were trained on a general dataset called COCO. I keep only the "person" results.

The library (Ultralytics) is optional. Its licence is AGPL-3.0, so I keep it out of the core package.

```sh
python -m pip install -e '.[detect]'
python -m football_audit.predict --model yolo11n.pt --limit 2   # quick test on 2 images
python -m football_audit.predict --model yolo11n.pt
python -m football_audit.predict --model yolo11m.pt
```

Model files download into `weights/` the first time. Each run writes `outputs/predictions/<model>.json`. That file contains the settings, the model file's checksum, the library versions, the timings and all boxes. Images without detections are kept, with an empty list. If an image is missing, the run stops before it starts.

Timing is measured per image from start to finish: opening the picture, resizing, running the model and cleaning up the output. The first images (warm-up) are left out.

| Setting | Value | Why |
| --- | --- | --- |
| `imgsz` | 1280 | Far-away players are tiny. At 640 they would disappear. Same for both models. |
| `conf` | 0.05 | Very low on purpose. The scoring tries many thresholds later, so nothing may be cut here. |
| `classes` | `[0]` | Only "person". |
| `iou` | 0.7 | Default value, written down. |
| `max_det` | 300 | Default value, written down. |
| device | `mps` if available, else `cpu` | Change it with `--device`. |

## 4. Score the models

```sh
python -m football_audit.evaluate --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json
python -m pip install -e '.[eval]'   # only needed for the cross-check
python -m football_audit.evaluate --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json --crosscheck
python -m football_audit.evaluate --gt data/manual/gt_yoel.json --pred outputs/predictions/yolo11n.json --out-dir outputs/results/yoel
```

The results go to `outputs/results/` (not in git). By default the scoring uses the official labels. With `--gt` you can score against other labels, such as my 30 hand-labelled images. Use a separate `--out-dir` so you don't overwrite the official results.

The exact rules:

- **Targets** are players and goalkeepers. Referees are never targets, so missing a referee is not a mistake.
- **A match** needs an IoU of at least 0.5. The stricter AP also tries 0.55, 0.6, up to 0.95. IoU is measured in plain pixel coordinates.
- **Matching order:** inside one image, detections go from highest to lowest confidence. Each one takes the unmatched target it overlaps most. Every target can be matched once.
- **Referee rule:** a leftover detection that overlaps a referee enough is ignored. It counts as neither correct nor a false alarm. If a detection fits both a player and a referee, it goes to the player.
- **Everything else:** leftover detections are false alarms (FP). Targets without a match are misses (FN).
- **Two thresholds** are reported: confidence 0.25, and the confidence with the best F1. For both we report TP, FP, FN, precision, recall and F1.
- **AP** uses the usual COCO method, over all images together.
- **Recall by size** (confidence 0.25, IoU 0.5): small is under 50 px tall, medium is 50–100 px, large is over 100 px.
- **Safety check:** the run fails with a clear message if the predictions don't cover exactly the same images as the labels.

**The cross-check.** `--crosscheck` compares my AP with the one from pycocotools, on a version of the task without the referee rule. The two numbers must agree within 0.005. If they don't, the command exits with an error.

## 5. Look at the mistakes

```sh
python -m pip install -e '.[viz]'   # only needed for the example pictures
python -m football_audit.errors --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json
```

Every false alarm and every miss gets a category. The matching code is the same as in the scoring step, so the counts add up exactly to the results table. Everything is written to `outputs/errors/<model>/` (not in git).

Each mistake gets all the tags that apply. Its main category is the first rule below that fits.

| Miss (FN) | Rule |
| --- | --- |
| `poor_localisation` | A detection with enough confidence overlaps the player a little (IoU 0.1 to 0.5), but not enough to match. |
| `occluded` | The player overlaps strongly with another person (IoU 0.3 or more), or at least half of the box lies inside another person's box. |
| `small` | Shorter than 50 pixels. |
| `truncated` | The box touches the edge of the image. |
| `other` | None of the above. |

| False alarm (FP) | Rule |
| --- | --- |
| `duplicate` | A second box on a player who already has a match. |
| `poor_localisation` | Overlaps a player a little (IoU 0.1 to 0.5). |
| `near_referee` | Overlaps a referee a little, but not enough to be ignored. |
| `likely_off_pitch` | Far outside the area where the labelled people stand: probably spectators, bench or staff. |
| `unexplained` | Everything else: an unlabelled person, or a real false alarm. |

**These categories are guesses from rules, not facts.** For example, in one image (SNGS-028, frame 000188) a spectator just above the advertising boards ended up under `unexplained` instead of `likely_off_pitch`. So the off-pitch rule can miss cases. Things like blur or camera cuts cannot be found by a rule. That is why there is a manual sample.

**The manual sample.** The tool picks 40 mistakes (20 false alarms and 20 misses) for `yolo11m`, spread over the categories. They are saved in `manual_sample.json`, next to a picture of each one. You fill in the `manual_category` and `note` fields by hand. The file `manual_sample.md` (in Dutch) lists the categories you can use. If you rerun the tool, it never overwrites a sample you already filled in.

The tool also saves up to 4 example pictures per category in `examples/`. Colours: green = matched target, red = missed target, grey = referee, blue = correct detection, orange = false alarm.

**Status:** the automatic part is done. The manual check of the 40 mistakes is not done yet.

## 6. Label images yourself

I labelled 30 images (3 from each of 10 clips) in Label Studio, without looking at the official boxes. The images are listed in `splits/manual_frames.json`.

```sh
python3 -m football_audit.labeling select    # writes splits/manual_frames.json
python3 -m football_audit.labeling prepare   # prepares the images and settings in data/manual
python3 -m football_audit.labeling convert data/manual/export.json
```

Label Studio is installed separately. Step-by-step instructions (in Dutch) are in the [labelling guide](labeling-guide.md).

## Reference results

The numbers quoted in the README. Official labels, 580 frames, `imgsz` 1280, Mac with Apple silicon (MPS).

| Model | AP@0.5 | AP@[.5:.95] | Time per frame |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.886 | 0.557 | 31 ms |
| YOLO11m | 0.922 | 0.625 | 124 ms |

- Recall by size for YOLO11m (confidence 0.25, IoU 0.5): about 97% of the players taller than 100 pixels, about 69% of the players shorter than 50 pixels.
- Error analysis at confidence 0.25, YOLO11m: 493 missed players and 1,160 false alarms. 238 of the misses have a box that sits slightly in the wrong place (`poor_localisation`), and 474 of the false alarms are probably people outside the pitch. These groups are rough guesses from rules.
- Own labels: 30 images, 515 boxes, drawn in Label Studio before looking at the official labels. AP@0.5 on those 30 images:

| Model | My first labels | My fixed labels | Official labels |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.2064 | 0.2076 | 0.8544 |
| YOLO11m | 0.2741 | 0.2779 | 0.8927 |

## What is inside a label file

Each clip has a file `SNGS-###/Labels-GameState.json`. Its layout looks like COCO, a common format for detection data. This is what the tool found in clip `SNGS-033`:

| Section | What it holds |
| --- | --- |
| `images` | 750 image records, with flags such as `is_labeled` and `has_labeled_person`. |
| `annotations` | 9,427 records. Each one points to an image and a category. A detection can have a box in `bbox_image`. |
| `categories` | 1 = player, 2 = goalkeeper, 3 = referee, 4 = ball, 5 = pitch, 6 = camera, 7 = other. |
| roles | The `role` field says ball, goalkeeper, player or referee. Some records have no role. |

## Data rules and local files

SoccerNet lists this dataset under GPL-3.0. It also has access rules for protected broadcast content, including an NDA for some datasets. Follow the rules for the material you use. [Dataset card](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/blob/ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9/README.md) · [SoccerNet data access](https://www.soccer-net.org/data)

Keep the zip, the images and all labels in `data/`. Keep model files in `weights/` and results in `outputs/`. These folders are not in git, so they never end up on GitHub. The repository only holds code, documentation and tests that use tiny made-up data.

The automatic checks (CI) also fail if a file looks like an image, video, label file or model, or if a file is bigger than 100 MiB.

## Check your changes

The tests run without internet. Install the development tools once in a virtual environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,eval,viz]'   # '.[dev]' alone also works; some tests are then skipped
python -m unittest discover -s tests -v
python -m football_audit.artifact_guard
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pip wheel --no-deps . --wheel-dir dist
```

The [project workflow](internal/sdlc.md) describes the checks and reviews for each ticket.
