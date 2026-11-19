import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from football_audit import evaluate


def gt_frame(boxes, clip="SNGS-001", name="000001.jpg", regions=None):
    """boxes: list of (x1, y1, x2, y2, role)."""
    rx, ry = regions if regions else ([], [])
    return {
        "clip_id": clip,
        "file_name": name,
        "image_id": clip + name,
        "width": 1920,
        "height": 1080,
        "ignore_regions_x": rx,
        "ignore_regions_y": ry,
        "boxes": [
            {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "role": role, "category_id": 1, "track_id": i}
            for i, (x1, y1, x2, y2, role) in enumerate(boxes)
        ],
    }


def pred_frame(boxes, clip="SNGS-001", name="000001.jpg"):
    """boxes: list of (x1, y1, x2, y2, score)."""
    return {
        "clip_id": clip,
        "file_name": name,
        "image_id": clip + name,
        "boxes": [
            {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s} for x1, y1, x2, y2, s in boxes
        ],
    }


def gt_doc(*frames):
    return {"source": {}, "frames": list(frames)}


def pred_doc(*frames, n_frames=None, limit=None):
    return {
        "config": {
            "n_frames": len(frames) if n_frames is None else n_frames,
            "manifest_frames": len(frames),
            "limit": limit,
            "manifest_sha256": "abc",
        },
        "timing": {},
        "frames": list(frames),
    }


def run(gt_frames, pred_frames, **kwargs):
    frames = evaluate.prepare(gt_doc(*gt_frames), pred_doc(*pred_frames), **kwargs)
    return evaluate.evaluate_frames(frames)


A = (0, 0, 10, 10, "player")
B = (100, 0, 110, 10, "goalkeeper")
REF = (200, 0, 210, 10, "referee")


class MatchingTests(unittest.TestCase):
    def test_perfect_match(self):
        r = run([gt_frame([A, B])], [pred_frame([(0, 0, 10, 10, 0.9), (100, 0, 110, 10, 0.8)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (2, 0, 0))
        self.assertEqual((op["precision"], op["recall"], op["f1"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(r["ap50"], 1.0)
        self.assertAlmostEqual(r["ap"], 1.0)

    def test_missed_player(self):
        r = run([gt_frame([A, B])], [pred_frame([(0, 0, 10, 10, 0.9)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (1, 0, 1))
        self.assertEqual(op["recall"], 0.5)

    def test_double_detection_is_one_tp_one_fp(self):
        r = run([gt_frame([A])], [pred_frame([(0, 0, 10, 10, 0.9), (0, 0, 10, 10, 0.8)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (1, 1, 0))

    def test_low_iou_is_fp_and_fn(self):
        # IoU = 40 / 160 = 0.25
        r = run([gt_frame([A])], [pred_frame([(0, 0, 10, 4, 0.9)])])
        self.assertEqual(r["operating_point"]["tp"], 0)
        r = run([gt_frame([A])], [pred_frame([(0, 6, 10, 16, 0.9)])])  # IoU = 40/160
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (0, 1, 1))

    def test_iou_exactly_at_threshold_matches(self):
        # IoU = 50 / 100 = 0.5 exactly.
        r = run([gt_frame([A])], [pred_frame([(0, 0, 10, 5, 0.9)])])
        self.assertEqual(r["operating_point"]["tp"], 1)

    def test_referee_hit_is_ignored(self):
        r = run([gt_frame([A, REF])], [pred_frame([(0, 0, 10, 10, 0.9), (200, 0, 210, 10, 0.8)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"], op["ignored"]), (1, 0, 0, 1))

    def test_referee_is_never_fn(self):
        r = run([gt_frame([A, REF])], [pred_frame([(0, 0, 10, 10, 0.9)])])
        op = r["operating_point"]
        self.assertEqual((op["fn"], op["ignored"]), (0, 0))

    def test_prediction_overlapping_player_and_referee_goes_to_player(self):
        # Player (0,0,10,10), referee (5,0,15,10). Prediction (1,0,11,10): IoU with the player
        # is 9/11 = 0.82, with the referee 6/14 = 0.43; use a referee that overlaps even more.
        ref = (2, 0, 12, 10, "referee")  # IoU with the prediction (1,0,11,10) is 9/11 as well
        r = run([gt_frame([A, ref])], [pred_frame([(1, 0, 11, 10, 0.9)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["ignored"]), (1, 0, 0))

    def test_second_prediction_on_matched_player_and_referee_is_ignored(self):
        ref = (2, 0, 12, 10, "referee")
        r = run(
            [gt_frame([A, ref])],
            [pred_frame([(1, 0, 11, 10, 0.9), (1, 0, 11, 10, 0.8)])],
        )
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["ignored"]), (1, 0, 1))

    def test_greedy_by_score_takes_best_iou_target(self):
        # Two targets side by side; the higher-scored prediction sits on the second.
        close = (0, 0, 10, 10, "player")
        far = (6, 0, 16, 10, "player")
        r = run(
            [gt_frame([close, far])],
            [pred_frame([(6, 0, 16, 10, 0.9), (0, 0, 10, 10, 0.8)])],
        )
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (2, 0, 0))

    def test_scores_below_operating_threshold_are_dropped(self):
        r = run([gt_frame([A])], [pred_frame([(0, 0, 10, 10, 0.2)])])
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (0, 0, 1))
        self.assertEqual(op["conf"], 0.25)

    def test_ignore_region_polygon_ignores_unmatched_prediction(self):
        regions = ([[500, 600, 600, 500]], [[0, 0, 100, 100]])
        r = run(
            [gt_frame([A], regions=regions)],
            [pred_frame([(0, 0, 10, 10, 0.9), (540, 40, 560, 60, 0.8)])],
        )
        op = r["operating_point"]
        self.assertEqual((op["tp"], op["fp"], op["ignored"]), (1, 0, 1))

    def test_unknown_ignore_region_format_fails(self):
        bad = gt_frame([A], regions=("nope", [1]))
        with self.assertRaisesRegex(ValueError, "ignore region"):
            evaluate.prepare(gt_doc(bad), pred_doc(pred_frame([])))
        short = gt_frame([A], regions=([[1, 2, 3]], [[1, 2]]))
        with self.assertRaisesRegex(ValueError, "ignore region"):
            evaluate.prepare(gt_doc(short), pred_doc(pred_frame([])))


class MetricTests(unittest.TestCase):
    def test_ap_hand_computed(self):
        # Two targets A=(0,0,10,10), B=(100,0,110,10).
        # Predictions by score: p1 0.9 exact on A (TP), p2 0.8 far away (FP),
        # p3 0.7 = (100,0,110,8) on B with IoU 80/100 = 0.8.
        # AP@0.5 (p3 is a TP): cumulative TP 1,1,2 and FP 0,1,1 give recall 0.5,0.5,1 and
        # precision 1,0.5,2/3. The envelope is 1,2/3,2/3. Recall points 0.00..0.50 (51 points)
        # read precision 1; points 0.51..1.00 (50 points) read 2/3.
        # AP = (51 + 50 * 2/3) / 101 = 0.834983.
        # IoU thresholds 0.50..0.80 (7 of them) give that same value. At 0.85, 0.90 and 0.95
        # p3 is an FP: recall peaks at 0.5, so AP = 51/101 = 0.504950.
        # AP@[.5:.95] = (7 * 84.3333/101 + 3 * 51/101) / 10 = 0.735974.
        b = (100, 0, 110, 10, "player")
        r = run(
            [gt_frame([A, b])],
            [pred_frame([(0, 0, 10, 10, 0.9), (500, 0, 510, 10, 0.8), (100, 0, 110, 8, 0.7)])],
        )
        self.assertAlmostEqual(r["ap50"], (51 + 50 * 2 / 3) / 101, places=9)
        expected = (7 * (51 + 50 * 2 / 3) / 101 + 3 * 51 / 101) / 10
        self.assertAlmostEqual(r["ap"], expected, places=9)
        self.assertAlmostEqual(r["ap"], 0.735974, places=6)

    def test_ap_ignores_referee_hits(self):
        r = run(
            [gt_frame([A, REF])],
            [pred_frame([(200, 0, 210, 10, 0.95), (0, 0, 10, 10, 0.9)])],
        )
        self.assertAlmostEqual(r["ap50"], 1.0)

    def test_size_buckets_by_height(self):
        # Heights 40 (small), 50 and 100 (medium), 101 (large). Detect small and large only.
        boxes = [
            (0, 0, 10, 40, "player"),
            (100, 0, 110, 50, "player"),
            (200, 0, 210, 100, "player"),
            (300, 0, 310, 101, "goalkeeper"),
        ]
        preds = [(0, 0, 10, 40, 0.9), (300, 0, 310, 101, 0.9)]
        r = run([gt_frame(boxes)], [pred_frame(preds)])
        sizes = r["size_recall"]
        self.assertEqual((sizes["small"]["n"], sizes["small"]["tp"]), (1, 1))
        self.assertEqual((sizes["medium"]["n"], sizes["medium"]["tp"]), (2, 0))
        self.assertEqual((sizes["large"]["n"], sizes["large"]["tp"]), (1, 1))
        self.assertEqual(sizes["medium"]["recall"], 0.0)
        self.assertEqual(sizes["large"]["recall"], 1.0)

    def test_best_f1_threshold(self):
        # Targets A and B. Scores: 0.9 TP on A, 0.6 FP, 0.4 TP on B, 0.2 FP.
        # conf 0.9: P 1, R 0.5, F1 0.667. conf 0.6: tp1 fp1 -> 0.5.
        # conf 0.4: tp2 fp1 -> P 0.667, R 1, F1 0.8 (best). conf 0.2 adds an FP: F1 0.667.
        preds = [
            (0, 0, 10, 10, 0.9),
            (500, 0, 510, 10, 0.6),
            (100, 0, 110, 10, 0.4),
            (700, 0, 710, 10, 0.2),
        ]
        r = run([gt_frame([A, B])], [pred_frame(preds)])
        best = r["best_f1"]
        self.assertEqual(best["conf"], 0.4)
        self.assertAlmostEqual(best["f1"], 0.8)
        self.assertEqual((best["tp"], best["fp"], best["fn"]), (2, 1, 0))
        op = r["operating_point"]  # conf 0.25 drops the 0.2 prediction
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (2, 1, 0))

    def test_no_targets_fails(self):
        with self.assertRaisesRegex(ValueError, "no target"):
            run([gt_frame([REF])], [pred_frame([])])

    def test_no_predictions_gives_zero(self):
        r = run([gt_frame([A])], [pred_frame([])])
        self.assertEqual(r["ap50"], 0.0)
        self.assertEqual(r["operating_point"]["f1"], 0.0)
        self.assertIsNone(r["best_f1"]["conf"])

    def test_variant_without_referee_ignore_counts_referee_hits_as_fp(self):
        frames = evaluate.prepare(
            gt_doc(gt_frame([A, REF])),
            pred_doc(pred_frame([(200, 0, 210, 10, 0.95), (0, 0, 10, 10, 0.9)])),
        )
        full = evaluate.evaluate_frames(frames)
        variant = evaluate.evaluate_frames(frames, ignore_referees=False)
        self.assertAlmostEqual(full["ap50"], 1.0)
        # FP first, then TP: precision 0.5 at recall 1 -> AP = 0.5.
        self.assertAlmostEqual(variant["ap50"], 0.5)
        self.assertEqual(variant["operating_point"]["ignored"], 0)
        self.assertEqual(variant["operating_point"]["fp"], 1)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.gt = gt_doc(gt_frame([A], name="1.jpg"), gt_frame([B], name="2.jpg"))

    def preds(self, names=("1.jpg", "2.jpg"), **kwargs):
        return pred_doc(*[pred_frame([], name=n) for n in names], **kwargs)

    def test_valid_inputs_pass(self):
        self.assertEqual(len(evaluate.prepare(self.gt, self.preds())), 2)

    def test_n_frames_must_match_manifest(self):
        doc = self.preds()
        doc["config"]["manifest_frames"] = 5
        with self.assertRaisesRegex(ValueError, "n_frames"):
            evaluate.prepare(self.gt, doc)

    def test_n_frames_must_match_frames_list(self):
        with self.assertRaisesRegex(ValueError, "n_frames"):
            evaluate.prepare(self.gt, self.preds(n_frames=7))

    def test_limit_must_be_null(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            evaluate.prepare(self.gt, self.preds(limit=2))

    def test_frame_sets_must_match(self):
        with self.assertRaisesRegex(ValueError, "missing from predictions"):
            evaluate.prepare(self.gt, self.preds(names=("1.jpg",)))
        with self.assertRaisesRegex(ValueError, "not in the ground truth"):
            evaluate.prepare(gt_doc(gt_frame([A], name="1.jpg")), self.preds())

    def test_subset_allowed_when_requested(self):
        gt = gt_doc(gt_frame([A], name="1.jpg"))
        frames = evaluate.prepare(gt, self.preds(), allow_subset=True)
        self.assertEqual([f.key for f in frames], [("SNGS-001", "1.jpg")])

    def test_subset_still_requires_all_gt_frames(self):
        with self.assertRaisesRegex(ValueError, "missing from predictions"):
            evaluate.prepare(self.gt, self.preds(names=("1.jpg",)), allow_subset=True)

    def test_duplicate_frames_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate.prepare(self.gt, self.preds(names=("1.jpg", "1.jpg")))

    def test_bad_box_fails(self):
        doc = self.preds()
        doc["frames"][0]["boxes"] = [{"x1": 0, "y1": 0, "x2": 1}]
        with self.assertRaisesRegex(ValueError, "box"):
            evaluate.prepare(self.gt, doc)

    def test_unknown_role_fails(self):
        gt = gt_doc(gt_frame([(0, 0, 1, 1, "ball")]))
        with self.assertRaisesRegex(ValueError, "role"):
            evaluate.prepare(gt, pred_doc(pred_frame([])))


class CliTests(unittest.TestCase):
    def test_writes_metrics_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = gt_doc(gt_frame([A, REF]))
            pred = pred_doc(pred_frame([(0, 0, 10, 10, 0.9)]))
            (root / "gt.json").write_text(json.dumps(gt))
            (root / "modelx.json").write_text(json.dumps(pred))
            out = root / "results"
            with contextlib.redirect_stdout(io.StringIO()):
                code = evaluate.main(
                    ["--gt", str(root / "gt.json"), "--pred", str(root / "modelx.json")]
                    + ["--out-dir", str(out)]
                )
            self.assertEqual(code, 0)
            metrics = json.loads((out / "metrics_modelx.json").read_text())
            self.assertEqual(metrics["operating_point"]["tp"], 1)
            self.assertIn("modelx", (out / "results.md").read_text())

    def test_failure_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gt.json").write_text(json.dumps(gt_doc(gt_frame([A]))))
            (root / "p.json").write_text(json.dumps(pred_doc(pred_frame([]), limit=1)))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = evaluate.main(
                    ["--gt", str(root / "gt.json"), "--pred", str(root / "p.json")]
                    + ["--out-dir", str(root / "o")]
                )
            self.assertEqual(code, 1)
            self.assertIn("limit", err.getvalue())


try:
    import pycocotools  # noqa: F401
except ImportError:
    HAVE_COCO = False
else:
    HAVE_COCO = True


@unittest.skipUnless(HAVE_COCO, "pycocotools not installed (eval extra)")
class CrossCheckTests(unittest.TestCase):
    def test_agrees_with_pycocotools_on_synthetic_frames(self):
        gt_frames, pred_frames = [], []
        for i in range(6):
            name = f"{i:06d}.jpg"
            targets = [(10 * j, 0, 10 * j + 8, 30 + 7 * i + j, "player") for j in range(5)]
            targets.append((900, 0, 910, 40, "referee"))
            gt_frames.append(gt_frame(targets, name=name))
            preds = [
                (
                    10 * j + (j % 3),
                    1,
                    10 * j + 8 + (i % 2),
                    30 + 7 * i + j - (j % 2) * 3,
                    0.9 - 0.07 * j,
                )
                for j in range(5)
            ]
            preds.append((900, 0, 910, 40, 0.5))  # referee hit
            preds.append((400 + i, 0, 420 + i, 30, 0.3 + 0.01 * i))
            pred_frames.append(pred_frame(preds, name=name))
        frames = evaluate.prepare(gt_doc(*gt_frames), pred_doc(*pred_frames))
        from football_audit import crosscheck

        result = crosscheck.cross_check(frames)
        self.assertLess(abs(result["diff_ap50"]), 0.005)
        self.assertLess(abs(result["diff_ap"]), 0.005)


if __name__ == "__main__":
    unittest.main()


class CrossCheckToleranceTests(unittest.TestCase):
    def test_cli_fails_when_crosscheck_difference_exceeds_tolerance(self):
        import json as _json
        import sys as _sys
        import tempfile as _tempfile
        import types
        from pathlib import Path as _Path
        from unittest import mock

        from football_audit import evaluate as ev

        gt = {
            "frames": [
                {
                    "clip_id": "SNGS-001",
                    "file_name": "000001.jpg",
                    "image_id": "1",
                    "width": 100,
                    "height": 100,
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
            "config": {"n_frames": 1, "limit": None},
            "frames": [
                {
                    "clip_id": "SNGS-001",
                    "file_name": "000001.jpg",
                    "image_id": "1",
                    "boxes": [{"x1": 0, "y1": 0, "x2": 10, "y2": 60, "score": 0.9}],
                }
            ],
        }
        fake = types.ModuleType("football_audit.crosscheck")
        fake.TOLERANCE = 0.005  # type: ignore[attr-defined]
        fake.cross_check = lambda frames: {  # type: ignore[attr-defined]
            "diff_ap50": 0.1,
            "diff_ap": 0.0,
        }
        with _tempfile.TemporaryDirectory() as tmp:
            root = _Path(tmp)
            (root / "gt.json").write_text(_json.dumps(gt))
            (root / "m.json").write_text(_json.dumps(pred))
            with (
                mock.patch.dict(_sys.modules, {"football_audit.crosscheck": fake}),
                mock.patch.object(_sys.modules["football_audit"], "crosscheck", fake, create=True),
                mock.patch("sys.stderr"),
                mock.patch("sys.stdout"),
            ):
                code = ev.main(
                    [
                        "--pred",
                        str(root / "m.json"),
                        "--gt",
                        str(root / "gt.json"),
                        "--out-dir",
                        str(root / "out"),
                        "--crosscheck",
                    ]
                )
        self.assertEqual(code, 1)
