import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from football_audit import errors, evaluate
from football_audit.evaluate import FrameData

HAS_PILLOW = importlib.util.find_spec("PIL") is not None


def frame(targets=(), referees=(), preds=(), key=("SNGS-001", "000001.jpg"), w=1920, h=1080):
    """targets/referees: (x1, y1, x2, y2); preds: (x1, y1, x2, y2, score)."""
    return FrameData(
        key,
        [tuple(map(float, t)) for t in targets],  # type: ignore[misc]
        [tuple(map(float, r)) for r in referees],  # type: ignore[misc]
        [],
        [(float(p[4]), tuple(map(float, p[:4]))) for p in preds],  # type: ignore[misc]
        float(w),
        float(h),
    )


def by_kind(analysis, kind):
    return [r for r in analysis.records if r.kind == kind]


def only(analysis, kind):
    found = by_kind(analysis, kind)
    assert len(found) == 1, found
    return found[0]


# Three well-separated targets whose bottom-centres span a triangle, each matched exactly,
# so a frame built from them has no errors of its own.
TRIANGLE = [(900, 300, 950, 500), (1100, 300, 1150, 500), (1000, 600, 1050, 800)]
TRIANGLE_PREDS = [(*t, 0.9) for t in TRIANGLE]


class FalseNegativeTests(unittest.TestCase):
    def test_poor_localisation(self):
        a = errors.analyse([frame([(100, 100, 200, 300)], preds=[(150, 100, 250, 300, 0.9)])])
        fn = only(a, "FN")
        self.assertEqual(fn.primary, "poor_localisation")
        self.assertEqual(fn.tags, ["poor_localisation"])
        self.assertEqual(only(a, "FP").primary, "poor_localisation")

    def test_occluded_by_iou_with_other_target(self):
        a = errors.analyse(
            [frame([(500, 300, 600, 500), (520, 300, 620, 500)], preds=[(500, 300, 600, 500, 0.9)])]
        )
        fn = only(a, "FN")
        self.assertEqual((fn.primary, fn.tags), ("occluded", ["occluded"]))

    def test_occluded_by_area_covered_and_small_tag(self):
        # Tiny box fully inside a big matched one: IoU is 0.04 but 100% of its area is covered.
        a = errors.analyse(
            [frame([(300, 300, 400, 500), (320, 320, 340, 360)], preds=[(300, 300, 400, 500, 0.9)])]
        )
        fn = only(a, "FN")
        self.assertEqual(fn.primary, "occluded")
        self.assertEqual(fn.tags, ["occluded", "small"])

    def test_occluded_by_referee(self):
        a = errors.analyse([frame([(500, 300, 600, 500)], referees=[(520, 300, 620, 500)])])
        self.assertEqual(only(a, "FN").primary, "occluded")

    def test_small(self):
        fn = only(errors.analyse([frame([(1000, 500, 1020, 540)])]), "FN")
        self.assertEqual((fn.primary, fn.tags), ("small", ["small"]))

    def test_small_boundary_is_strictly_below_50(self):
        fn = only(errors.analyse([frame([(1000, 500, 1020, 550)])]), "FN")
        self.assertEqual((fn.primary, fn.tags), ("other", []))

    def test_truncated_within_two_pixels(self):
        for box in [(0, 300, 100, 500), (2, 300, 100, 500), (1800, 300, 1918, 500)]:
            with self.subTest(box=box):
                fn = only(errors.analyse([frame([box])]), "FN")
                self.assertEqual((fn.primary, fn.tags), ("truncated", ["truncated"]))
        fn = only(errors.analyse([frame([(3, 300, 100, 500)])]), "FN")
        self.assertEqual(fn.primary, "other")

    def test_truncated_uses_frame_size(self):
        fn = only(errors.analyse([frame([(500, 300, 640, 480)], w=640, h=480)]), "FN")
        self.assertEqual(fn.primary, "truncated")

    def test_other(self):
        fn = only(errors.analyse([frame([(800, 300, 900, 500)])]), "FN")
        self.assertEqual((fn.primary, fn.tags), ("other", []))

    def test_all_tags_and_primary_order(self):
        # Small, truncated and occluded at once: all tags, occluded wins before small.
        a = errors.analyse(
            [frame([(0, 300, 20, 340), (5, 300, 25, 340)], preds=[(5, 300, 25, 340, 0.9)])]
        )
        fn = only(a, "FN")
        self.assertEqual(fn.tags, ["occluded", "small", "truncated"])
        self.assertEqual(fn.primary, "occluded")

    def test_poor_localisation_beats_occluded(self):
        # B is occluded by A and also has a prediction with IoU 0.33 on it.
        a = errors.analyse(
            [
                frame(
                    [(500, 300, 600, 500), (520, 300, 620, 500)],
                    preds=[(500, 300, 600, 500, 0.9), (560, 300, 660, 500, 0.8)],
                )
            ]
        )
        fn = only(a, "FN")
        self.assertEqual(fn.tags, ["poor_localisation", "occluded"])
        self.assertEqual(fn.primary, "poor_localisation")

    def test_low_score_prediction_is_below_the_cut(self):
        a = errors.analyse([frame([(800, 300, 900, 500)], preds=[(800, 300, 900, 500, 0.2)])])
        self.assertEqual((a.tp, a.fn, a.fp, a.ignored), (0, 1, 0, 0))
        self.assertEqual(only(a, "FN").primary, "other")
        a = errors.analyse(
            [frame([(800, 300, 900, 500)], preds=[(800, 300, 900, 500, 0.2)])], conf=0.1
        )
        self.assertEqual((a.tp, a.fn), (1, 0))

    def test_tp_of_a_neighbour_is_not_poor_localisation(self):
        # The only prediction is a TP for A; it overlaps missed B with IoU 0.25 (in [0.1, 0.5)).
        a = errors.analyse(
            [frame([(500, 300, 600, 500), (560, 300, 660, 500)], preds=[(500, 300, 600, 500, 0.9)])]
        )
        fn = only(a, "FN")
        self.assertNotIn("poor_localisation", fn.tags)
        self.assertEqual(fn.primary, "other")

    def test_poor_localisation_ignores_predictions_below_the_cut(self):
        a = errors.analyse([frame([(100, 100, 200, 300)], preds=[(150, 100, 250, 300, 0.1)])])
        self.assertEqual(only(a, "FN").primary, "other")


class FalsePositiveTests(unittest.TestCase):
    def test_duplicate(self):
        a = errors.analyse(
            [
                frame(
                    [(100, 100, 200, 300)],
                    preds=[(100, 100, 200, 300, 0.9), (105, 100, 205, 300, 0.5)],
                )
            ]
        )
        fp = only(a, "FP")
        self.assertEqual((fp.primary, fp.tags), ("duplicate", ["duplicate"]))
        self.assertEqual(fp.score, 0.5)

    def test_poor_localisation(self):
        fp = only(
            errors.analyse([frame([(100, 100, 200, 300)], preds=[(150, 100, 250, 300, 0.9)])]), "FP"
        )
        self.assertEqual((fp.primary, fp.tags), ("poor_localisation", ["poor_localisation"]))

    def test_near_referee(self):
        a = errors.analyse(
            [frame(referees=[(100, 100, 200, 300)], preds=[(150, 100, 250, 300, 0.9)])]
        )
        fp = only(a, "FP")
        self.assertEqual((fp.primary, fp.tags), ("near_referee", ["near_referee"]))

    def test_referee_overlap_above_threshold_is_ignored_not_fp(self):
        a = errors.analyse(
            [frame(referees=[(100, 100, 200, 300)], preds=[(100, 100, 200, 300, 0.9)])]
        )
        self.assertEqual((a.fp, a.ignored), (0, 1))

    def test_likely_off_pitch(self):
        a = errors.analyse([frame(TRIANGLE, preds=[*TRIANGLE_PREDS, (10, 10, 60, 100, 0.9)])])
        fp = only(a, "FP")
        self.assertEqual((fp.primary, fp.tags), ("likely_off_pitch", ["likely_off_pitch"]))

    def test_within_margin_of_hull_is_unexplained(self):
        # Bottom-centre (1025, 900) is 100 px from the hull; the margin is 10% of 1920 = 192.
        a = errors.analyse([frame(TRIANGLE, preds=[*TRIANGLE_PREDS, (1000, 800, 1050, 900, 0.9)])])
        self.assertEqual(only(a, "FP").primary, "unexplained")

    def test_inside_hull_is_unexplained(self):
        a = errors.analyse([frame(TRIANGLE, preds=[*TRIANGLE_PREDS, (1000, 510, 1040, 580, 0.9)])])
        fp = only(a, "FP")
        self.assertEqual((fp.primary, fp.tags), ("unexplained", []))

    def test_without_reference_points_is_unexplained(self):
        self.assertEqual(
            only(errors.analyse([frame(preds=[(10, 10, 60, 100, 0.9)])]), "FP").primary,
            "unexplained",
        )

    def test_far_but_overlapping_gt_is_not_off_pitch(self):
        # Touches a huge referee box (IoU < 0.1) so it has an overlap: not off-pitch, although its
        # bottom-centre (1245, 100) is far outside the hull.
        a = errors.analyse(
            [
                frame(
                    TRIANGLE,
                    referees=[(0, 0, 1000, 100)],
                    preds=[*TRIANGLE_PREDS, (990, 0, 1500, 100, 0.9)],
                )
            ]
        )
        self.assertEqual(only(a, "FP").primary, "unexplained")

    def test_precedence_duplicate_before_poor_localisation(self):
        # Duplicate of target A, and also IoU 0.33 with target B: duplicate wins, both tags.
        a = errors.analyse(
            [
                frame(
                    [(100, 100, 200, 300), (190, 100, 290, 300)],
                    preds=[
                        (100, 100, 200, 300, 0.9),
                        (130, 100, 230, 300, 0.5),
                        (190, 100, 290, 300, 0.8),
                    ],
                )
            ]
        )
        fp = only(a, "FP")
        self.assertEqual(fp.primary, "duplicate")
        self.assertEqual(fp.tags, ["duplicate", "poor_localisation"])

    def test_precedence_poor_localisation_before_near_referee(self):
        a = errors.analyse(
            [
                frame(
                    [(100, 100, 200, 300)],
                    referees=[(120, 100, 220, 300)],
                    preds=[(180, 100, 280, 300, 0.9)],
                )
            ]
        )
        fp = only(a, "FP")
        self.assertEqual(fp.tags, ["poor_localisation", "near_referee"])
        self.assertEqual(fp.primary, "poor_localisation")

    def test_below_cut_predictions_are_not_errors(self):
        a = errors.analyse([frame(preds=[(10, 10, 60, 100, 0.2)])])
        self.assertEqual(a.fp, 0)


class TotalsAndSummaryTests(unittest.TestCase):
    def mixed(self):
        return [
            frame(
                TRIANGLE,
                preds=[*TRIANGLE_PREDS, (10, 10, 60, 100, 0.9), (1000, 510, 1040, 580, 0.6)],
            ),
            frame(
                [
                    (100, 100, 200, 300),
                    (500, 300, 600, 500),
                    (520, 300, 620, 500),
                    (1000, 500, 1020, 540),
                ],
                referees=[(1300, 100, 1400, 300)],
                preds=[
                    (150, 100, 250, 300, 0.9),
                    (500, 300, 600, 500, 0.8),
                    (505, 300, 605, 500, 0.4),
                    (1350, 100, 1450, 300, 0.7),
                    (1300, 100, 1400, 300, 0.7),
                    (700, 700, 760, 800, 0.1),
                ],
                key=("SNGS-002", "000002.jpg"),
            ),
        ]

    def test_counts_equal_evaluate_totals(self):
        frames = self.mixed()
        a = errors.analyse(frames)
        point = evaluate.counts_at(evaluate.match_all(frames, 0.5), 0.25)
        self.assertEqual(
            (a.tp, a.fp, a.fn, a.ignored), (point["tp"], point["fp"], point["fn"], point["ignored"])
        )
        self.assertGreater(a.fp, 2)
        self.assertGreaterEqual(a.fn, 2)
        summary = errors.summarise(a)
        self.assertEqual(sum(c["count"] for c in summary["fp"]["categories"].values()), point["fp"])
        self.assertEqual(sum(c["count"] for c in summary["fn"]["categories"].values()), point["fn"])
        self.assertEqual(
            summary["totals"],
            {"tp": point["tp"], "fp": point["fp"], "fn": point["fn"], "ignored": point["ignored"]},
        )

    def test_summary_shares_and_mean_height(self):
        summary = errors.summarise(errors.analyse(self.mixed()))
        fn = summary["fn"]["categories"]
        self.assertAlmostEqual(sum(c["share"] for c in fn.values()), 1.0)
        self.assertEqual(fn["small"]["count"], 1)
        self.assertEqual(fn["small"]["mean_height"], 40.0)
        self.assertEqual(fn["other"]["count"], 0)
        self.assertEqual(fn["other"]["mean_height"], None)
        self.assertEqual(list(fn), list(errors.FN_CATEGORIES))
        self.assertEqual(list(summary["fp"]["categories"]), list(errors.FP_CATEGORIES))

    def test_empty_analysis(self):
        summary = errors.summarise(errors.analyse([frame()]))
        self.assertEqual(summary["totals"]["fp"], 0)
        self.assertEqual(summary["fp"]["categories"]["duplicate"]["share"], 0.0)

    def test_ids_are_unique_and_stable(self):
        ids = [r.id for r in errors.analyse(self.mixed()).records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [r.id for r in errors.analyse(self.mixed()).records])

    def test_markdown_lists_every_category(self):
        text = errors.render_markdown("m", errors.summarise(errors.analyse(self.mixed())))
        for name in (*errors.FP_CATEGORIES, *errors.FN_CATEGORIES):
            self.assertIn(f"| {name} |", text)


class HullTests(unittest.TestCase):
    def test_convex_hull_drops_interior_and_collinear_points(self):
        points = [(0, 0), (10, 0), (10, 10), (0, 10), (5, 5), (5, 0)]
        self.assertEqual(sorted(errors.convex_hull(points)), [(0, 0), (0, 10), (10, 0), (10, 10)])

    def test_convex_hull_degenerate(self):
        self.assertEqual(errors.convex_hull([]), [])
        self.assertEqual(errors.convex_hull([(1, 1), (1, 1)]), [(1, 1)])
        self.assertEqual(sorted(errors.convex_hull([(0, 0), (4, 0), (2, 0)])), [(0, 0), (4, 0)])

    def test_outside_expanded_hull(self):
        points = [(0, 0), (100, 0), (100, 100), (0, 100)]
        self.assertFalse(errors.outside_expanded_hull((50, 50), points, 10))
        self.assertFalse(errors.outside_expanded_hull((105, 50), points, 10))
        self.assertTrue(errors.outside_expanded_hull((111, 50), points, 10))
        self.assertFalse(errors.outside_expanded_hull((107, 107), points, 10))  # corner: dist 9.9
        self.assertTrue(errors.outside_expanded_hull((108, 108), points, 10))  # corner: dist 11.3

    def test_outside_expanded_hull_point_and_segment(self):
        self.assertFalse(errors.outside_expanded_hull((5, 0), [(0, 0)], 10))
        self.assertTrue(errors.outside_expanded_hull((11, 0), [(0, 0)], 10))
        self.assertFalse(errors.outside_expanded_hull((50, 9), [(0, 0), (100, 0)], 10))
        self.assertTrue(errors.outside_expanded_hull((50, 11), [(0, 0), (100, 0)], 10))
        self.assertFalse(errors.outside_expanded_hull((50, 50), [], 10))


class SamplingTests(unittest.TestCase):
    def test_spread_is_even_deterministic_and_complete_when_small(self):
        items = list(range(100))
        self.assertEqual(errors.spread(items, 4), [12, 37, 62, 87])
        self.assertEqual(errors.spread(items, 4), errors.spread(items, 4))
        self.assertEqual(errors.spread([1, 2], 4), [1, 2])
        self.assertEqual(errors.spread(items, 0), [])

    def test_allocate_is_proportional_with_minimum_one(self):
        got = errors.allocate({"a": 900, "b": 90, "c": 9, "d": 1}, 20)
        self.assertEqual(sum(got.values()), 20)
        self.assertTrue(all(v >= 1 for v in got.values()))
        self.assertGreater(got["a"], got["b"])
        self.assertGreaterEqual(got["b"], got["c"])

    def test_allocate_skips_missing_and_caps_at_available(self):
        self.assertEqual(errors.allocate({"a": 5, "b": 0, "c": 2}, 20), {"a": 5, "c": 2})
        got = errors.allocate({"a": 50, "b": 1}, 20)
        self.assertEqual(got, {"a": 19, "b": 1})
        self.assertEqual(errors.allocate({"a": 3, "b": 3, "c": 3}, 2), {"a": 1, "b": 1})

    def records(self):
        out = []
        counts = {
            "FP": {"duplicate": 30, "unexplained": 60, "likely_off_pitch": 2},
            "FN": {"small": 50, "other": 5, "occluded": 1},
        }
        n = 0
        for kind, cats in counts.items():
            for cat, count in cats.items():
                for i in range(count):
                    n += 1
                    out.append(
                        errors.ErrorRecord(
                            id=f"{kind}-{n:04d}",
                            kind=kind,
                            clip=f"SNGS-{i % 7:03d}",
                            file_name=f"{i:06d}.jpg",
                            frame_index=n,
                            box=(0.0, 0.0, 10.0, 10.0),
                            score=0.5 if kind == "FP" else None,
                            tags=[cat],
                            primary=cat,
                            height=10.0,
                        )
                    )
        return out

    def test_choose_sample_is_stratified_and_deterministic(self):
        records = self.records()
        sample = errors.choose_sample(records, per_kind=20)
        self.assertEqual(sample, errors.choose_sample(list(reversed(records)), per_kind=20))
        for kind, cats in (
            ("FP", {"duplicate", "unexplained", "likely_off_pitch"}),
            ("FN", {"small", "other", "occluded"}),
        ):
            picked = [r for r in sample if r.kind == kind]
            self.assertEqual(len(picked), 20)
            self.assertEqual({r.primary for r in picked}, cats)
            self.assertEqual(len({r.id for r in picked}), 20)
        small = [r for r in sample if r.primary == "small"]
        other = [r for r in sample if r.primary == "other"]
        self.assertGreater(len(small), len(other))

    def test_choose_sample_takes_all_when_fewer_than_requested(self):
        records = [r for r in self.records() if r.kind == "FN"][:7]
        self.assertEqual(len(errors.choose_sample(records, per_kind=20)), 7)


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def synthetic_files(root):
    gt_frames = []
    pred_frames = []
    for n, f in enumerate(
        [
            frame(
                TRIANGLE,
                preds=[*TRIANGLE_PREDS, (10, 10, 60, 100, 0.9)],
                key=("SNGS-001", "000001.jpg"),
            ),
            frame(
                [(800, 300, 900, 500), (100, 100, 200, 300)],
                preds=[(150, 100, 250, 300, 0.9)],
                key=("SNGS-002", "000002.jpg"),
            ),
        ]
    ):
        clip, name = f.key
        gt_frames.append(
            {
                "clip_id": clip,
                "file_name": name,
                "width": 1920,
                "height": 1080,
                "boxes": [
                    {"x1": t[0], "y1": t[1], "x2": t[2], "y2": t[3], "role": "player"}
                    for t in f.targets
                ],
            }
        )
        pred_frames.append(
            {
                "clip_id": clip,
                "file_name": name,
                "boxes": [
                    {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "score": s}
                    for s, b in f.predictions
                ],
            }
        )
    gt = root / "gt.json"
    pred = root / "model_a.json"
    write_json(gt, {"frames": gt_frames})
    write_json(
        pred,
        {
            "config": {"n_frames": 2, "manifest_frames": 2, "limit": None},
            "frames": pred_frames,
        },
    )
    return gt, pred


class CliTests(unittest.TestCase):
    def run_cli(self, root, *extra, blocked_pillow=False):
        gt, pred = synthetic_files(root)
        argv = ["--gt", str(gt), "--pred", str(pred), "--out-dir", str(root / "out"), *extra]
        out = io.StringIO()
        patch = mock.patch.dict(
            sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageDraw": None}
        )
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            if blocked_pillow:
                with patch:
                    code = errors.main(argv)
            else:
                code = errors.main(argv)
        return code, out.getvalue(), root / "out" / "model_a"

    def test_writes_json_and_markdown_and_skips_images_without_pillow(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, output, out = self.run_cli(
                Path(tmp), "--sample-model", "model_a", blocked_pillow=True
            )
            self.assertEqual(code, 0, output)
            self.assertIn("Pillow", output)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["totals"]["tp"], 3)
            self.assertEqual((summary["totals"]["fp"], summary["totals"]["fn"]), (2, 2))
            self.assertEqual(summary["config"], {"conf": 0.25, "iou": 0.5})
            self.assertTrue((out / "summary.md").read_text().startswith("# Error analysis"))
            records = json.loads((out / "errors.json").read_text())
            self.assertEqual(len(records), 4)
            self.assertEqual(
                set(records[0]),
                {"id", "kind", "clip_id", "file_name", "box", "score", "tags", "primary", "height"},
            )
            self.assertFalse((out / "examples").exists())
            sample = json.loads((out / "manual_sample.json").read_text())
            self.assertEqual(len(sample), 4)
            for row in sample:
                self.assertEqual((row["manual_category"], row["note"]), ("", ""))
                self.assertIsNone(row["crop"])
            text = (out / "manual_sample.md").read_text()
            for name in errors.MANUAL_CATEGORIES:
                self.assertIn(f"`{name}`", text)

    def test_sample_only_for_sample_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, out = self.run_cli(Path(tmp), "--sample-model", "other_model", "--no-images")
            self.assertEqual(code, 0)
            self.assertFalse((out / "manual_sample.json").exists())

    def test_failure_on_bad_input(self):
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            code = errors.main(["--gt", "/nonexistent.json", "--pred", "/nonexistent.json"])
        self.assertEqual(code, 1)

    @unittest.skipUnless(HAS_PILLOW, "Pillow (viz extra) not installed")
    def test_images_with_pillow(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for clip, name in (("SNGS-001", "000001.jpg"), ("SNGS-002", "000002.jpg")):
                (root / "frames" / clip).mkdir(parents=True)
                Image.new("RGB", (1920, 1080), (40, 90, 40)).save(root / "frames" / clip / name)
            code, output, out = self.run_cli(
                root, "--frames", str(root / "frames"), "--sample-model", "model_a"
            )
            self.assertEqual(code, 0, output)
            examples = sorted(p.name for p in (out / "examples").glob("*.jpg"))
            self.assertIn("fp_likely_off_pitch_1.jpg", examples)
            self.assertIn("fn_other_1.jpg", examples)
            with Image.open(out / "examples" / "fp_likely_off_pitch_1.jpg") as image:
                self.assertEqual(image.width, 1280)
                self.assertGreater(image.height, 720)
            sample = json.loads((out / "manual_sample.json").read_text())
            for row in sample:
                self.assertTrue((out / row["crop"]).is_file(), row)


class RequirePillowTests(unittest.TestCase):
    def test_clear_error_without_pillow(self):
        from football_audit import error_images

        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageDraw": None}):
            with self.assertRaises(error_images.VizUnavailable) as ctx:
                error_images.require_pillow()
        self.assertIn("viz", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()


class ManualWorkProtectionTests(unittest.TestCase):
    def test_filled_manual_sample_is_detected(self):
        import tempfile as _tempfile
        from pathlib import Path as _Path

        with _tempfile.TemporaryDirectory() as tmp:
            path = _Path(tmp) / "manual_sample.json"
            self.assertFalse(errors.manual_work_present(path))
            path.write_text('[{"id": "FP-00001", "manual_category": "", "note": ""}]')
            self.assertFalse(errors.manual_work_present(path))
            path.write_text('[{"id": "FP-00001", "manual_category": "blur", "note": ""}]')
            self.assertTrue(errors.manual_work_present(path))

    def test_write_outputs_keeps_filled_manual_sample(self):
        import json as _json
        import tempfile as _tempfile
        from pathlib import Path as _Path

        a = errors.analyse([frame([(800, 300, 900, 500)], preds=[(100, 100, 150, 200, 0.9)])])
        with _tempfile.TemporaryDirectory() as tmp:
            model_dir = _Path(tmp) / "m"
            model_dir.mkdir()
            filled = [{"id": "FN-00001", "manual_category": "blur", "note": "mine"}]
            (model_dir / "manual_sample.json").write_text(_json.dumps(filled))
            notes = errors.write_outputs("m", a, model_dir, "m", _Path(tmp), images=False)
            self.assertEqual(_json.loads((model_dir / "manual_sample.json").read_text()), filled)
            self.assertTrue(any("kept it unchanged" in n for n in notes))


class FrameSizeTests(unittest.TestCase):
    def test_frame_with_boxes_needs_size(self):
        from football_audit import evaluate as ev

        gt = {
            "frames": [
                {
                    "clip_id": "SNGS-001",
                    "file_name": "000001.jpg",
                    "image_id": "1",
                    "ignore_regions_x": [],
                    "ignore_regions_y": [],
                    "boxes": [
                        {
                            "x1": 0,
                            "y1": 0,
                            "x2": 10,
                            "y2": 60,
                            "role": "player",
                            "category_id": 1,
                            "track_id": 1,
                        }
                    ],
                }
            ]
        }
        pred = {
            "config": {"n_frames": 1, "manifest_frames": 1, "limit": None},
            "frames": [
                {"clip_id": "SNGS-001", "file_name": "000001.jpg", "image_id": "1", "boxes": []}
            ],
        }
        with self.assertRaisesRegex(ValueError, "width/height"):
            ev.prepare(gt, pred, allow_subset=True)
