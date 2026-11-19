import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


class InventoryCLI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Path(directory.name) / "valid.zip"
        label = {
            "images": [{"image_id": 7, "is_labeled": True}],
            "annotations": [
                {"category_id": 1, "attributes": {"role": "player"}},
                {"category_id": 5, "lines": {}},
            ],
            "categories": [{"id": 1, "name": "player"}, {"id": 5, "name": "pitch"}],
            "info": {},
        }
        with ZipFile(self.archive, "w", ZIP_DEFLATED) as archive:
            archive.writestr("SNGS-052/Labels-GameState.json", "invalid on purpose")
            archive.writestr("SNGS-033/Labels-GameState.json", json.dumps(label))
            archive.writestr("SNGS-033/img1/000007.jpg", b"synthetic image placeholder")
            archive.writestr("__MACOSX/SNGS-033/._Labels-GameState.json", "")
            archive.writestr("extras/settings.json", "{}")

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "football_audit", "--archive", str(self.archive), *args],
            capture_output=True,
            text=True,
        )

    def test_lists_sorted_clips_without_parsing_labels(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout), {"clip_count": 2, "clip_ids": ["SNGS-033", "SNGS-052"]}
        )

    def test_inspects_only_the_selected_label(self):
        result = self.cli("--clip", "SNGS-033")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)["label"]
        self.assertEqual(summary["clip_id"], "SNGS-033")
        self.assertEqual(summary["top_level_keys"], ["annotations", "categories", "images", "info"])
        self.assertEqual(summary["image_count"], 1)
        self.assertEqual(summary["annotation_count"], 2)
        self.assertEqual(summary["image_fields"], ["image_id", "is_labeled"])
        self.assertEqual(summary["annotation_fields"], ["attributes", "category_id", "lines"])
        self.assertEqual(
            summary["categories"], [{"id": 1, "name": "player"}, {"id": 5, "name": "pitch"}]
        )
        self.assertEqual(summary["roles"], ["player"])

    def test_unknown_clip_and_malformed_label_report_a_cli_error(self):
        for clip in ("SNGS-999", "SNGS-052"):
            with self.subTest(clip=clip):
                result = self.cli("--clip", clip)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(clip, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_empty_archive_cannot_be_mistaken_for_a_valid_inventory(self):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("readme.txt", "synthetic")
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Labels-GameState.json", result.stderr)

    def test_corrupt_deflate_stream_returns_a_cli_error_without_traceback(self):
        with ZipFile(self.archive, "w", ZIP_DEFLATED) as archive:
            archive.writestr(
                "SNGS-033/Labels-GameState.json",
                json.dumps({"images": [], "annotations": [], "categories": []}) + " " * 100_000,
            )
            info = archive.getinfo("SNGS-033/Labels-GameState.json")

        with self.archive.open("r+b") as archive:
            archive.seek(info.header_offset)
            header = archive.read(30)
            filename_length, extra_length = struct.unpack_from("<HH", header, 26)
            data_offset = info.header_offset + 30 + filename_length + extra_length
            archive.seek(data_offset)
            first_byte = archive.read(1)
            archive.seek(data_offset)
            archive.write(bytes([first_byte[0] ^ 0xFF]))

        result = self.cli("--clip", "SNGS-033")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Inventory failed:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_label_whose_declared_size_exceeds_the_limit(self):
        from football_audit.__main__ import read_label_bytes

        with ZipFile(self.archive, "w", ZIP_DEFLATED) as archive:
            archive.writestr("label.json", b"x" * 10_000)
            info = archive.getinfo("label.json")

            with self.assertRaisesRegex(ValueError, "limit"):
                read_label_bytes(archive, info, max_bytes=1_024)

    def test_reads_label_payload_in_bounded_chunks(self):
        from unittest.mock import patch
        from zipfile import ZipExtFile

        from football_audit.__main__ import read_label_bytes

        payload = b"x" * 1_000
        with ZipFile(self.archive, "w", ZIP_DEFLATED) as archive:
            archive.writestr("label.json", payload)
            info = archive.getinfo("label.json")
            requested_sizes = []
            original_read = ZipExtFile.read

            def record_read(member, size=-1):
                requested_sizes.append(size)
                return original_read(member, size)

            with (
                patch.object(ZipExtFile, "read", record_read),
                patch("football_audit.__main__.LABEL_READ_CHUNK_BYTES", 128),
            ):
                self.assertEqual(read_label_bytes(archive, info, max_bytes=2_000), payload)

        self.assertGreater(len(requested_sizes), 1)
        self.assertTrue(all(0 < size <= 128 for size in requested_sizes))
