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
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m football_audit.artifact_guard
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pip wheel --no-deps . --wheel-dir dist
```

The [project workflow](docs/sdlc.md) describes the checks and review steps for each ticket.
