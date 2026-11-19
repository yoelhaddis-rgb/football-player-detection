import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from football_audit import select_frames as sel
from football_audit.remote import RangeReader


def image(n, labeled=True, person=True):
    return {
        "image_id": f"100{n:06d}",
        "file_name": f"{n:06d}.jpg",
        "is_labeled": labeled,
        "has_labeled_person": person,
        "width": 1920,
        "height": 1080,
        "ignore_regions_x": [[1, 2]],
        "ignore_regions_y": [],
    }


def box(image_id, track, category, role, x=10, y=20, w=30, h=40):
    return {
        "image_id": image_id,
        "track_id": track,
        "category_id": category,
        "attributes": {"role": role},
        "bbox_image": {"x": x, "y": y, "w": w, "h": h},
    }


def make_label(frames=10, unlabeled=()):
    images = [image(n, labeled=n not in unlabeled) for n in range(1, frames + 1)]
    annotations = []
    for row in images:
        iid = row["image_id"]
        annotations += [
            box(iid, 1, 1, "player"),
            box(iid, 2, 3, "referee", x=5, y=6, w=7, h=8),
            box(iid, 3, 4, "ball"),
            {"image_id": iid, "track_id": 4, "category_id": 5, "attributes": {"role": None}},
        ]
    return {"images": images, "annotations": annotations, "categories": []}


def make_zip(path_or_buffer, clips):
    with ZipFile(path_or_buffer, "w", ZIP_STORED) as archive:
        for clip, label in clips.items():
            archive.writestr(
                f"{clip}/Labels-GameState.json", json.dumps(label), compress_type=ZIP_DEFLATED
            )
            for row in label["images"]:
                archive.writestr(
                    f"{clip}/img1/{row['file_name']}", b"jpg" + row["image_id"].encode()
                )


class Selection(unittest.TestCase):
    def test_ties_go_to_the_earlier_frame_and_picks_are_unique(self):
        self.assertEqual(sel.select_positions(10, list(range(10)), 2), [2, 7])
        self.assertEqual(sel.select_positions(10, [2, 3], 2), [2, 3])

    def test_selection_spreads_over_the_whole_clip_and_is_deterministic(self):
        picks = sel.select_positions(750, list(range(750)), 10)
        self.assertEqual(picks, sel.select_positions(750, list(range(750)), 10))
        self.assertEqual(len(set(picks)), 10)
        self.assertEqual(picks[0], 37)
        self.assertTrue(all(74 <= b - a <= 76 for a, b in zip(picks, picks[1:])))

    def test_short_clip_takes_all_candidates(self):
        self.assertEqual(sel.select_positions(10, [1, 4, 8], 5), [1, 4, 8])

    def test_unlabeled_frames_are_never_candidates(self):
        label = make_label(10, unlabeled={2, 3, 4})
        files = [f["file_name"] for f in sel.select_frames_for_clip(label, 4)[0]]
        self.assertEqual(len(files), 4)
        for n in (2, 3, 4):
            self.assertNotIn(f"{n:06d}.jpg", files)

    def test_person_flag_is_required(self):
        label = make_label(4)
        label["images"][0]["has_labeled_person"] = False
        files = [f["file_name"] for f in sel.select_frames_for_clip(label, 4)[0]]
        self.assertEqual(files, ["000002.jpg", "000003.jpg", "000004.jpg"])


class GroundTruth(unittest.TestCase):
    def test_bbox_converted_referee_kept_ball_excluded_and_counted(self):
        label = make_label(2)
        record, excluded = sel.ground_truth_for_frame("SNGS-001", label, "000001.jpg")
        self.assertEqual(
            record["boxes"],
            [
                {
                    "x1": 10,
                    "y1": 20,
                    "x2": 40,
                    "y2": 60,
                    "role": "player",
                    "category_id": 1,
                    "track_id": 1,
                },
                {
                    "x1": 5,
                    "y1": 6,
                    "x2": 12,
                    "y2": 14,
                    "role": "referee",
                    "category_id": 3,
                    "track_id": 2,
                },
            ],
        )
        self.assertEqual(excluded, {"ball": 1})
        self.assertEqual(record["width"], 1920)
        self.assertEqual(record["ignore_regions_x"], [[1, 2]])
        self.assertEqual(record["image_id"], "100000001")

    def test_join_uses_image_id_not_file_name_order(self):
        # image_id is unrelated to file_name and stored as int; boxes differ per frame.
        label = {
            "images": [
                {**image(1), "image_id": 905},
                {**image(2), "image_id": 17},
            ],
            "annotations": [box(17, 8, 2, "goalkeeper", x=100), box(905, 9, 1, "player", x=1)],
            "categories": [],
        }
        record, _ = sel.ground_truth_for_frame("SNGS-001", label, "000002.jpg")
        self.assertEqual(record["image_id"], "17")
        self.assertEqual(
            [(b["track_id"], b["x1"], b["role"]) for b in record["boxes"]], [(8, 100, "goalkeeper")]
        )

    def test_role_that_contradicts_category_is_rejected(self):
        label = make_label(1)
        label["annotations"][0]["attributes"]["role"] = "goalkeeper"  # category 1 = player
        with self.assertRaisesRegex(ValueError, "category 1"):
            sel.ground_truth_for_frame("SNGS-001", label, "000001.jpg")

    def test_unknown_box_category_is_counted_not_dropped(self):
        label = make_label(1)
        label["annotations"].append(box(label["images"][0]["image_id"], 9, 42, None))
        _, excluded = sel.ground_truth_for_frame("SNGS-001", label, "000001.jpg")
        self.assertEqual(excluded, {"ball": 1, "unknown_category_42": 1})


class Pipeline(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive = self.root / "valid.zip"
        self.clips = {"SNGS-002": make_label(20, unlabeled={1, 2}), "SNGS-001": make_label(10)}
        make_zip(self.archive, self.clips)
        self.manifest = self.root / "splits" / "eval_frames.json"
        self.out = self.root / "data" / "eval"

    def run_cli(self, *extra, archive=True):
        args = ["--manifest", str(self.manifest), "--out", str(self.out), "--per-clip", "3"]
        if archive:
            args += ["--archive", str(self.archive)]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = sel.main([*args, *extra])
        return status, out.getvalue(), err.getvalue()

    def test_manifest_is_byte_identical_and_has_no_boxes(self):
        self.assertEqual(self.run_cli()[0], 0)
        first = self.manifest.read_bytes()
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(first, self.manifest.read_bytes())
        data = json.loads(first)
        self.assertEqual(data["per_clip"], 3)
        self.assertIn("selection_rule", data)
        self.assertIn("revision", data["source"])
        keys = [(f["clip_id"], f["file_name"]) for f in data["frames"]]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), 6)
        for frame in data["frames"]:
            self.assertEqual(set(frame), {"clip_id", "file_name", "image_id"})
        self.assertNotIn("boxes", first.decode())

    def test_manifest_only_writes_no_frames_or_ground_truth(self):
        status, out, err = self.run_cli("--manifest-only")
        self.assertEqual(status, 0, err)
        self.assertTrue(self.manifest.exists())
        self.assertFalse(self.out.exists())

    def test_full_run_extracts_frames_and_ground_truth(self):
        status, out, err = self.run_cli()
        self.assertEqual(status, 0, err)
        frames = sorted(self.out.glob("frames/*/*.jpg"))
        self.assertEqual(len(frames), 6)
        gt = json.loads((self.out / "gt_official.json").read_text())
        self.assertEqual(len(gt["frames"]), 6)
        self.assertEqual(
            {b["role"] for f in gt["frames"] for b in f["boxes"]}, {"player", "referee"}
        )
        self.assertIn("ball", out)
        self.assertIn("SNGS-001", out + str(self.clips))

    def test_short_clip_is_reported(self):
        self.clips["SNGS-001"] = make_label(10, unlabeled=set(range(1, 9)))
        make_zip(self.archive, self.clips)
        status, out, err = self.run_cli()
        self.assertEqual(status, 0, err)
        self.assertIn("SNGS-001", out.split("fewer")[1])
        data = json.loads(self.manifest.read_text())
        self.assertEqual(sum(f["clip_id"] == "SNGS-001" for f in data["frames"]), 2)

    def test_existing_jpg_with_expected_size_is_not_rewritten(self):
        self.run_cli()
        target = next(self.out.glob("frames/SNGS-001/*.jpg"))
        marker = target.read_bytes()
        mtime = target.stat().st_mtime_ns
        with patch.object(sel, "write_frame", side_effect=AssertionError("rewrite")):
            status, out, err = self.run_cli()
        self.assertEqual(status, 0, err)
        self.assertEqual(target.read_bytes(), marker)
        self.assertEqual(target.stat().st_mtime_ns, mtime)

    def test_wrong_sized_jpg_is_replaced(self):
        self.run_cli()
        target = next(self.out.glob("frames/SNGS-001/*.jpg"))
        expected = target.read_bytes()
        target.write_bytes(b"x")
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(target.read_bytes(), expected)


class RemoteRequests(unittest.TestCase):
    def test_request_count_is_bounded(self):
        buffer = io.BytesIO()
        clips = {"SNGS-001": make_label(20), "SNGS-002": make_label(20)}
        make_zip(buffer, clips)
        data = buffer.getvalue()
        reads = []

        def respond(request, **kwargs):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            start, end = map(int, match.groups())
            reads.append(end + 1 - start)
            response = io.BytesIO(data[start : end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            return response

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, err = io.StringIO(), io.StringIO()
            with (
                patch("urllib.request.urlopen", side_effect=respond),
                patch.object(sel, "ARCHIVE_SIZE", len(data)),
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                status = sel.main(
                    [
                        "--manifest",
                        str(root / "m.json"),
                        "--out",
                        str(root / "out"),
                        "--per-clip",
                        "4",
                    ]
                )
            self.assertEqual(status, 0, err.getvalue())
        # Directory lookup (a few requests) plus one per label and one per frame.
        self.assertLessEqual(len(reads), 4 + 2 + 8)
        self.assertIn("bytes transferred", out.getvalue())


class Budget(unittest.TestCase):
    def test_budget_is_a_constructor_parameter(self):
        with RangeReader("https://example.invalid/a.zip", 1000, budget_bytes=10) as reader:
            with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected")):
                with self.assertRaisesRegex(ValueError, "budget"):
                    reader.read(11)

    def test_default_budget_stays_32_mib(self):
        with RangeReader("https://example.invalid/a.zip", 1000) as reader:
            self.assertEqual(reader.remaining, 32 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
