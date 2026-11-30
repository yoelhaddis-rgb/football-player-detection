# Football player detection audit

Auditing YOLO11 person detection on broadcast football: an honest evaluation, with a custom AP metric verified against pycocotools.

![YOLO11m person detections (orange boxes) on a women's World Cup match photo](docs/img/detection-example.jpg)

*Illustration only: YOLO11m, `imgsz` 1280, confidence 0.25, class "person", drawn by [`scripts/render_example.py`](scripts/render_example.py). The photo is not from SoccerNet. "Germany vs Spain women world cup 2019" by [Liondartois](https://commons.wikimedia.org/wiki/User:Liondartois), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Germany_vs_Spain_women_world_cup_2019.jpg). Boxes added; this version is shared under the same licence. Note the bench staff that are also detected as "person".*

## Results

The two COCO-pretrained models were evaluated as they come (no training) on the same 580 SoccerNet frames from 58 clips, against the official labels. Players and goalkeepers are the targets.

| Model | AP@0.5 | AP@[.5:.95] | Time per frame |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.886 | 0.557 | 31 ms |
| YOLO11m | 0.922 | 0.625 | 124 ms |

Time per frame was measured on a Mac with Apple silicon (MPS).

- Recall for small players (under 50 px tall) is about 69% for YOLO11m (confidence 0.25), against about 97% for large players (over 100 px).
- My own AP code agrees with pycocotools to within 1e-5.
- On 30 frames that I labelled myself, blind, AP is 0.2064 to 0.2779 for the two models, against 0.8544 to 0.8927 on the same frames with the official labels. The answer key matters as much as the model.

## What I did

1. **Looked at the data first.** The dataset (SoccerNet GSR-2025) is one 11 GB zip. I wrote a reader that fetches only the parts it needs with HTTP range requests.
2. **Fixed the test frames.** 10 frames from each of the 58 clips by a deterministic rule with no randomness, saved in [`splits/eval_frames.json`](splits/eval_frames.json).
3. **Ran both models** as-is, with the same settings and no training.
4. **Scored them** with my own AP code, cross-checked against pycocotools. The 155 tests, ruff and strict mypy run in CI.
5. **Looked at the errors.** At confidence 0.25, YOLO11m missed 493 players and gave 1,160 false alarms. Simple rules sort these into groups, such as poor localisation (238 misses) and probably off-pitch people (474 false alarms).

## Decisions

| Decision | Alternative | Why |
| --- | --- | --- |
| Measure only, no training | Fine-tune straight away | An honest baseline first; otherwise you cannot tell whether an improvement is real |
| `imgsz` 1280 | Default 640, faster | Far-away players are only a few pixels tall at 640 and cannot be found |
| Confidence threshold 0.05 | Default 0.25 | AP sweeps all thresholds itself, so nothing is thrown away beforehand |
| Own metric code plus a cross-check | pycocotools only | I understand every line, and the check shows it is right (difference below 1e-5) |
| Referees are ignored | Count them as errors | The model only knows "person"; counting a box on a referee as an error punishes it for something it never learned. This raises the score slightly, and the docs say so |
| Fixed rule for the frames | Random selection | No cherry-picking; every run uses the same 580 frames |

## Limitations

- No training: this is an audit of ready-made models, not an improved detector.
- The error taxonomy is heuristic: rules, not facts. The manual check of a sample of 40 mistakes is still open.
- The 30 self-labelled frames come from a single labeller (me), and I drew loose boxes, so that comparison is only partly about the models.
- No confidence intervals are reported.
- The images, labels and model files are not in the repository (SoccerNet data is research-only). Rerunning needs your own SoccerNet access.

## Reproduce

```sh
python3 -m football_audit.select_frames                     # 580 frames, needs SoccerNet access
python -m pip install -e '.[detect]' && python -m football_audit.predict --model yolo11m.pt   # also yolo11n.pt
python -m pip install -e '.[eval]' && python -m football_audit.evaluate --pred outputs/predictions/yolo11n.json outputs/predictions/yolo11m.json --crosscheck
```

Every step, setting and scoring rule is in [`docs/reproduce.md`](docs/reproduce.md).

## Licenses

- My own code: MIT, see [`LICENSE`](LICENSE).
- Ultralytics YOLO is AGPL-3.0. It is an optional extra and is kept out of the core package.
- SoccerNet GSR-2025 data is listed under GPL-3.0 and is for research use; no SoccerNet frames are published here.
- Example photo: CC BY-SA 4.0, see the credit above.

Code mostly written by coding agents in a ticket, build and independent-review workflow I set up (logs in docs/internal). I chose the questions, metrics, goals and what to accept, and labelled the 30 own frames myself.
