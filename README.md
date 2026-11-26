# How well does YOLO find football players on TV footage?

I wanted to find out where a general-purpose detector could help with football footage and where it would struggle. For my Forward Football internship preparation, I compared two pretrained YOLO models on the same SoccerNet frames. I also labelled 30 frames by hand to see how my own boxes affected the numbers.

## What I found

| Model | AP at IoU 0.50 | AP across IoU 0.50–0.95 | Mean time per frame |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.886 | 0.557 | 31 ms |
| YOLO11m | 0.922 | 0.625 | 124 ms |

Both models saw the same 580 frames. The larger model scored higher and took about four times as long on the MPS test machine. Timing includes image decoding, preprocessing and postprocessing, with warm-up excluded.

Distance was a problem. At confidence 0.25 and IoU 0.50, YOLO11m found about 69% of players and keepers shorter than 50 pixels, compared with 97% of those taller than 100 pixels. The model outputs the generic `person` class. For this audit, players and keepers were targets and referee detections could be ignored under the matching rules.

## How the audit worked

1. **Inspect the data.** The inventory reads the ZIP directory and selected labels from SoccerNet GSR-2025 using HTTP range requests. That let the project check the source structure without downloading the entire 11 GB archive.
2. **Fix the evaluation set.** Select 10 eligible frames from each of 58 validation clips using a deterministic rule. The checked-in manifest records the frame IDs and dataset revision.
3. **Run both detectors.** Use COCO-pretrained YOLO11n and YOLO11m at the same image size with the same settings. Keep person detections, and record confidence, timing, model weights hash and library versions. Both models used their existing weights.
4. **Score the boxes.** Match higher-confidence detections first, with one match per labelled target. IoU measures the shared area divided by the combined area of two boxes. AP summarizes precision and recall across confidence levels. The evaluator was cross-checked with pycocotools on a version of the task with referee ignoring disabled.
5. **Inspect the errors.** At the operating point above, YOLO11m had 493 unmatched targets and 1,160 false positives. The automatic rules flagged poor box placement for 238 misses and classified 474 false positives as likely off-pitch. These are rule-based categories. The separate review sample of 40 errors is prepared and still awaits manual classification.

## What changed when I drew the boxes

I drew 515 boxes in Label Studio across 30 frames from 10 clips before consulting the official labels. I marked players, keepers and referees. I then used the same saved model predictions to score those exact frames against both sets of labels.

| Model | My first export | My revised export | SoccerNet labels |
| --- | ---: | ---: | ---: |
| YOLO11n AP@0.50 | 0.2064 | 0.2076 | 0.8544 |
| YOLO11m AP@0.50 | 0.2741 | 0.2779 | 0.8927 |

My boxes often left more space around the players. In one follow-up check I tightened three boxes on a single frame. Both models then gained one valid match at the same operating point, with their predictions held fixed. This showed me how much box placement can matter even when a person and the model point to the same player. The two label sets also differ in which boxes they include, so this edit explains one concrete case rather than the whole gap.

My next step would be to review a sample of the box disagreements and finish the 40-case error review before drawing stronger conclusions about what to change in the detector.

## Read or run the project

- [Reproduction guide](docs/reproduce.md) for setup, dataset selection, inference, evaluation and error analysis.
- [Evaluation manifest](splits/eval_frames.json) and [manual labelling manifest](splits/manual_frames.json).
- [Dutch hand-labelling guide](docs/labeling-guide.md).
- [Python CI](.github/workflows/python.yml) for Python 3.11 and 3.13 checks, offline tests and the protected-artifact guard.

The repository contains the Python pipeline, tests, manifests and reported aggregate results. SoccerNet images, label files, model weights and per-frame outputs stay local. Obtain dataset access through SoccerNet to reproduce the measurements.

For interview practice, download the [Dutch slide deck](docs/interview-presentatie.html) and open the HTML file in a browser. Each topic includes a practice question with an expandable answer.
