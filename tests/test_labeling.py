import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from football_audit import labeling


def fake_manifest(clips=58, per_clip=10):
    frames = []
    for c in range(clips):
        for n in range(per_clip):
            frames.append(
                {
                    "clip_id": f"SNGS-{c:03d}",
                    "file_name": f"{n * 10 + 1:06d}.jpg",
                    "image_id": f"{c}{n:06d}",
                }
            )
    return {"frames": frames}


def result(label="player", x=10.0, y=20.0, w=5.0, h=10.0, rotation=0, ow=1920, oh=1080):
    return {
        "type": "rectanglelabels",
        "original_width": ow,
        "original_height": oh,
        "value": {
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "rotation": rotation,
            "rectanglelabels": [label],
        },
    }


def task(frame, results, lead_time=100.0, cancelled=False):
    return {
        "id": 1,
        "data": {
            "image": "/data/local-files/?d=images/x.jpg",
            "clip_id": frame["clip_id"],
            "file_name": frame["file_name"],
            "image_id": frame["image_id"],
        },
        "annotations": [{"result": results, "lead_time": lead_time, "was_cancelled": cancelled}],
    }


class SelectTests(unittest.TestCase):
    def test_selects_30_deterministic_frames(self):
        manifest = fake_manifest()
        picked = labeling.select_frames(manifest["frames"])
        self.assertEqual(len(picked), 30)
        clips = sorted({f["clip_id"] for f in picked})
        self.assertEqual(len(clips), 10)
        self.assertEqual(clips[0], "SNGS-000")
        self.assertEqual(clips[-1], "SNGS-057")
        first = [f["file_name"] for f in picked if f["clip_id"] == "SNGS-000"]
        self.assertEqual(first, ["000011.jpg", "000041.jpg", "000071.jpg"])
        self.assertEqual(picked, labeling.select_frames(manifest["frames"]))

    def test_rejects_short_clip(self):
        manifest = fake_manifest(per_clip=5)
        with self.assertRaises(ValueError):
            labeling.select_frames(manifest["frames"])

    def test_rejects_too_few_clips(self):
        with self.assertRaises(ValueError):
            labeling.select_frames(fake_manifest(clips=5)["frames"])

    def test_select_command_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "m.json"
            out = root / "manual_frames.json"
            manifest.write_text(json.dumps(fake_manifest()))
            args = ["select", "--manifest", str(manifest), "--out", str(out)]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(labeling.main(args), 0)
                first = out.read_bytes()
                self.assertEqual(labeling.main(args), 0)
            self.assertEqual(first, out.read_bytes())
            data = json.loads(first)
            self.assertEqual(len(data["frames"]), 30)
            self.assertIn("selection_rule", data)
            self.assertNotIn("boxes", first.decode())


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.frames = labeling.select_frames(fake_manifest()["frames"])
        self.manual = self.root / "manual_frames.json"
        self.manual.write_text(labeling.selection_bytes(self.frames).decode())
        self.frames_dir = self.root / "frames"
        for f in self.frames:
            path = self.frames_dir / f["clip_id"] / f["file_name"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"jpg")

    def test_prepare_writes_tasks_and_config(self):
        out = self.root / "manual"
        args = [
            "prepare",
            "--selection",
            str(self.manual),
            "--frames",
            str(self.frames_dir),
            "--out",
            str(out),
        ]
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(labeling.main(args), 0)
        tasks = json.loads((out / "tasks.json").read_text())
        self.assertEqual(len(tasks), 30)
        self.assertTrue(tasks[0]["data"]["image"].startswith("/data/local-files/?d=images/"))
        self.assertNotIn("boxes", json.dumps(tasks))
        self.assertNotIn("predictions", tasks[0])
        for t in tasks:
            name = t["data"]["image"].split("d=", 1)[1]
            self.assertTrue((out / name).is_file())
        config = (out / "label_config.xml").read_text()
        for label in ("player", "goalkeeper", "referee"):
            self.assertIn(f'value="{label}"', config)
        self.assertIn("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT", buf.getvalue())

    def test_prepare_fails_on_missing_frame(self):
        f = self.frames[0]
        (self.frames_dir / f["clip_id"] / f["file_name"]).unlink()
        with redirect_stderr(io.StringIO()) as err:
            code = labeling.main(
                [
                    "prepare",
                    "--selection",
                    str(self.manual),
                    "--frames",
                    str(self.frames_dir),
                    "--out",
                    str(self.root / "manual"),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn(f["file_name"], err.getvalue())


class ConvertTests(unittest.TestCase):
    def setUp(self):
        self.frames = labeling.select_frames(fake_manifest()["frames"])

    def export(self, **overrides):
        tasks = [task(f, [result()]) for f in self.frames]
        for index, value in overrides.items():
            tasks[int(index[1:])] = value
        return tasks

    def test_percent_to_pixels(self):
        tasks = self.export()
        doc = labeling.convert_export(tasks, self.frames)
        box = doc["frames"][0]["boxes"][0]
        self.assertEqual(
            box,
            {
                "x1": 192,
                "y1": 216,
                "x2": 288,
                "y2": 324,
                "role": "player",
                "category_id": 1,
                "track_id": None,
            },
        )
        self.assertEqual(doc["frames"][0]["width"], 1920)
        self.assertEqual(doc["frames"][0]["ignore_regions_x"], [])
        self.assertEqual(doc["lead_times"][labeling.frame_key(self.frames[0])], 100.0)
        self.assertEqual(len(doc["frames"]), 30)

    def test_roles_to_categories(self):
        tasks = self.export(
            t0=task(
                self.frames[0],
                [result("goalkeeper"), result("referee"), result("player")],
            )
        )
        boxes = labeling.convert_export(tasks, self.frames)["frames"][0]["boxes"]
        self.assertEqual([b["category_id"] for b in boxes], [2, 3, 1])

    def test_edge_clamping_and_float_noise(self):
        tasks = self.export(t0=task(self.frames[0], [result(x=95.0, w=5.000000001, y=0, h=100)]))
        box = labeling.convert_export(tasks, self.frames)["frames"][0]["boxes"][0]
        self.assertEqual((box["x2"], box["y1"], box["y2"]), (1920, 0, 1080))

    def test_far_outside_fails(self):
        tasks = self.export(t0=task(self.frames[0], [result(x=95.0, w=10.0)]))
        with self.assertRaisesRegex(ValueError, "outside"):
            labeling.convert_export(tasks, self.frames)

    def test_rotation_fails(self):
        tasks = self.export(t0=task(self.frames[0], [result(rotation=5)]))
        with self.assertRaisesRegex(ValueError, "rotation"):
            labeling.convert_export(tasks, self.frames)

    def test_unknown_label_fails(self):
        tasks = self.export(t0=task(self.frames[0], [result("ball")]))
        with self.assertRaisesRegex(ValueError, "unknown label"):
            labeling.convert_export(tasks, self.frames)

    def test_zero_size_fails(self):
        tasks = self.export(t0=task(self.frames[0], [result(w=0.0)]))
        with self.assertRaisesRegex(ValueError, "empty box"):
            labeling.convert_export(tasks, self.frames)

    def test_missing_frame_fails(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            labeling.convert_export(self.export()[:-1], self.frames)

    def test_unselected_frame_fails(self):
        extra = task({"clip_id": "SNGS-999", "file_name": "000001.jpg", "image_id": "x"}, [])
        with self.assertRaisesRegex(ValueError, "not in the selection"):
            labeling.convert_export(self.export() + [extra], self.frames)

    def test_empty_frame_fails_unless_allowed(self):
        tasks = self.export(t0=task(self.frames[0], []))
        with self.assertRaisesRegex(ValueError, "no annotation"):
            labeling.convert_export(tasks, self.frames)
        doc = labeling.convert_export(tasks, self.frames, allow_empty=True)
        self.assertEqual(doc["frames"][0]["boxes"], [])

    def test_cancelled_only_counts_as_empty(self):
        tasks = self.export(t0=task(self.frames[0], [result()], cancelled=True))
        with self.assertRaisesRegex(ValueError, "no annotation"):
            labeling.convert_export(tasks, self.frames)

    def test_two_annotations_fail(self):
        t = task(self.frames[0], [result()])
        t["annotations"].append(dict(t["annotations"][0]))
        with self.assertRaisesRegex(ValueError, "more than one"):
            labeling.convert_export(self.export(t0=t), self.frames)

    def test_missing_lead_time_is_skipped(self):
        t = task(self.frames[0], [result()])
        del t["annotations"][0]["lead_time"]
        doc = labeling.convert_export(self.export(t0=t), self.frames)
        self.assertNotIn(labeling.frame_key(self.frames[0]), doc["lead_times"])

    def test_non_rectangle_result_fails(self):
        r = result()
        r["type"] = "polygonlabels"
        with self.assertRaisesRegex(ValueError, "rectangle"):
            labeling.convert_export(self.export(t0=task(self.frames[0], [r])), self.frames)

    def test_convert_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sel = root / "sel.json"
            sel.write_bytes(labeling.selection_bytes(self.frames))
            export = root / "export.json"
            export.write_text(json.dumps(self.export()))
            out = root / "gt_yoel.json"
            with redirect_stdout(io.StringIO()):
                code = labeling.main(
                    ["convert", str(export), "--selection", str(sel), "--out", str(out)]
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(json.loads(out.read_text())["frames"]), 30)
            export.write_text(json.dumps(self.export()[:-1]))
            with redirect_stderr(io.StringIO()) as err:
                code = labeling.main(
                    ["convert", str(export), "--selection", str(sel), "--out", str(out)]
                )
            self.assertEqual(code, 1)
            self.assertIn("missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
