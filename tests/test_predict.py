import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from football_audit import predict


class Vec:
    """Stands in for a torch tensor: only tolist() is used."""

    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


class FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = Vec(xyxy)
        self.conf = Vec(conf)


class FakeResult:
    def __init__(self, xyxy, conf):
        self.boxes = FakeBoxes(xyxy, conf)


class FakeNoBoxes:
    boxes = None


def write_manifest(directory, frames):
    path = Path(directory) / "manifest.json"
    path.write_text(json.dumps({"frames": frames}))
    return path


FRAMES = [
    {"clip_id": "SNGS-002", "file_name": "000002.jpg", "image_id": "2002000002"},
    {"clip_id": "SNGS-001", "file_name": "000001.jpg", "image_id": "2001000001"},
]


class ManifestTests(unittest.TestCase):
    def test_keeps_manifest_order_and_hashes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(tmp, FRAMES)
            frames, digest = predict.load_manifest(path)
            self.assertEqual([f["clip_id"] for f in frames], ["SNGS-002", "SNGS-001"])
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_rejects_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(tmp, [{"clip_id": "SNGS-001"}])
            with self.assertRaisesRegex(ValueError, "file_name"):
                predict.load_manifest(path)

    def test_missing_frames_are_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SNGS-002").mkdir()
            (root / "SNGS-002" / "000002.jpg").write_bytes(b"x")
            with self.assertRaisesRegex(FileNotFoundError, "SNGS-001/000001.jpg"):
                predict.frame_paths(FRAMES, root)

    def test_frame_paths_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in FRAMES:
                (root / f["clip_id"]).mkdir()
                (root / f["clip_id"] / f["file_name"]).write_bytes(b"x")
            paths = predict.frame_paths(FRAMES, root)
            self.assertEqual(paths[0], root / "SNGS-002" / "000002.jpg")


class BoxTests(unittest.TestCase):
    def test_rounds_coordinates_but_keeps_full_scores(self):
        result = FakeResult([[1.23456, 2.0, 100.999, 200.5]], [0.123456])
        self.assertEqual(
            predict.boxes_from_result(result),
            [{"x1": 1.23, "y1": 2.0, "x2": 101.0, "y2": 200.5, "score": 0.123456}],
        )

    def test_empty_and_missing_boxes(self):
        self.assertEqual(predict.boxes_from_result(FakeResult([], [])), [])
        self.assertEqual(predict.boxes_from_result(FakeNoBoxes()), [])

    def test_length_mismatch_fails(self):
        with self.assertRaises(ValueError):
            predict.boxes_from_result(FakeResult([[1, 2, 3, 4]], []))


class TimingTests(unittest.TestCase):
    def test_stats_in_milliseconds(self):
        stats = predict.timing_stats([0.1, 0.3, 0.2])
        self.assertAlmostEqual(stats["total_seconds"], 0.6, places=6)
        self.assertAlmostEqual(stats["per_frame_mean_ms"], 200.0, places=3)
        self.assertAlmostEqual(stats["per_frame_median_ms"], 200.0, places=3)
        self.assertIs(stats["warmup_excluded"], True)

    def test_empty_fails(self):
        with self.assertRaises(ValueError):
            predict.timing_stats([])


class ConfigTests(unittest.TestCase):
    def test_record_has_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "yolo11n.pt"
            weights.write_bytes(b"abc")
            config = predict.config_record(
                weights,
                imgsz=1280,
                conf=0.05,
                iou=0.7,
                max_det=300,
                device="cpu",
                manifest_sha256="m" * 64,
                versions={"ultralytics": "1", "torch": "2", "python": "3"},
            )
        self.assertEqual(config["model_file"], "yolo11n.pt")
        self.assertEqual(config["weights_sha256"], hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(config["classes"], [0])
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["manifest_sha256"], "m" * 64)
        self.assertEqual(config["versions"]["torch"], "2")
        self.assertEqual(config["iou"], 0.7)

    def test_choose_device(self):
        self.assertEqual(predict.choose_device("auto", mps_available=True), "mps")
        self.assertEqual(predict.choose_device("auto", mps_available=False), "cpu")
        self.assertEqual(predict.choose_device("cpu", mps_available=True), "cpu")


class OutputTests(unittest.TestCase):
    def test_every_frame_present_with_ids(self):
        boxes = [[{"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0, "score": 0.5}], []]
        document = predict.build_document({"a": 1}, {"total_seconds": 1.0}, FRAMES, boxes)
        self.assertEqual([f["image_id"] for f in document["frames"]], ["2002000002", "2001000001"])
        self.assertEqual(len(document["frames"][0]["boxes"]), 1)
        self.assertEqual(document["frames"][1]["boxes"], [])
        self.assertEqual(set(document), {"config", "timing", "frames"})

    def test_count_mismatch_fails(self):
        with self.assertRaises(ValueError):
            predict.build_document({}, {}, FRAMES, [[]])

    def test_atomic_write_leaves_no_part_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "out.json"
            predict.write_json_atomic(target, {"a": 1})
            self.assertEqual(json.loads(target.read_text()), {"a": 1})
            self.assertEqual([p.name for p in target.parent.iterdir()], ["out.json"])


class RunTests(unittest.TestCase):
    def test_limit_and_run_with_fake_model(self):
        calls = []

        def fake_infer(path):
            calls.append(path)
            return FakeResult([[1, 2, 3, 4]], [0.9])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            for f in FRAMES:
                (frames_dir / f["clip_id"]).mkdir(parents=True, exist_ok=True)
                (frames_dir / f["clip_id"] / f["file_name"]).write_bytes(b"x")
            manifest = write_manifest(tmp, FRAMES)
            weights = root / "w.pt"
            weights.write_bytes(b"w")
            out = root / "out"
            path = predict.run_prediction(
                weights,
                manifest,
                frames_dir,
                out,
                fake_infer,
                imgsz=1280,
                conf=0.05,
                iou=0.7,
                max_det=300,
                device="cpu",
                versions={"ultralytics": "1", "torch": "2", "python": "3"},
                limit=1,
            )
            self.assertEqual(path, out / "w.limit1.json")  # never overwrites a full run
            self.assertFalse((out / "w.json").exists())
            document = json.loads(path.read_text())
            self.assertEqual(len(document["frames"]), 1)
            self.assertEqual(document["frames"][0]["clip_id"], "SNGS-002")
            self.assertEqual(len(calls), 2)  # one warm-up call plus one timed frame
            self.assertEqual(document["timing"]["warmup_excluded"], True)
            config = document["config"]
            self.assertEqual(
                (config["limit"], config["n_frames"], config["manifest_frames"]), (1, 1, 2)
            )
            self.assertEqual(
                (config["half"], config["agnostic_nms"], config["augment"]), (False, False, False)
            )

    def test_missing_frame_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_manifest(tmp, FRAMES)
            weights = Path(tmp) / "w.pt"
            weights.write_bytes(b"w")

            def never(paths):
                raise AssertionError("inference must not start")

            with self.assertRaises(FileNotFoundError):
                predict.run_prediction(
                    weights,
                    manifest,
                    Path(tmp) / "none",
                    Path(tmp) / "out",
                    never,
                    imgsz=1280,
                    conf=0.05,
                    iou=0.7,
                    max_det=300,
                    device="cpu",
                    versions={},
                )


class CliTests(unittest.TestCase):
    def test_help_works_without_ultralytics(self):
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()):
            predict.main(["--limit", "0"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
