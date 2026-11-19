import io
import json
import re
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from zipfile import ZipFile

from football_audit import __main__ as cli


class RangeInventory(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        self.members = {}
        with ZipFile(buffer, "w") as archive:
            for name, body in (
                ("SNGS-001/img1/000001.jpg", b"fake pixels"),
                ("SNGS-002/Labels-GameState.json", b"unselected"),
                (
                    "SNGS-001/Labels-GameState.json",
                    b'{"images": [], "annotations": [], "categories": []}',
                ),
            ):
                archive.writestr(name, body)
                end = buffer.tell()
                self.members[name] = (end - len(body), end)
        self.data = buffer.getvalue()
        self.reads = []
        self.body_reads = []

    def run_remote(self, *args, fault=None):
        # Replace only HTTP. The CLI, ZIP parser and member reads are real.
        def respond(request, **kwargs):
            header = request.get_header("Range") or ""
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", header)
            self.assertIsNotNone(match, "every GET must specify a bounded range")
            start, end = map(int, match.groups())
            self.reads.append((start, end + 1))
            payload = self.data[start : end + 1]
            if fault == "short":
                payload = payload[:-1]
            response = io.BytesIO(payload)
            response.status = 200 if fault == "ignored" else 206
            if fault == "wrong":
                content_range = "bytes 0-0/1"
            elif fault == "size":
                content_range = f"bytes {start}-{end}/{len(self.data) + 1}"
            else:
                content_range = f"bytes {start}-{end}/{len(self.data)}"
            response.headers = {"Content-Range": content_range}
            original_read = response.read

            def read(size=-1):
                self.body_reads.append(size)
                self.assertGreater(size, 0, "body reads must be bounded")
                return original_read(size)

            response.read = read
            return response

        out, err = io.StringIO(), io.StringIO()
        with (
            patch("urllib.request.urlopen", side_effect=respond),
            patch.object(cli, "ARCHIVE_SIZE", len(self.data)),
            patch.object(sys, "argv", ["football_audit", *args]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                status = cli.main()
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def test_remote_listing_skips_all_member_payloads(self):
        status, out, err = self.run_remote()
        self.assertEqual(status, 0, err)
        self.assertEqual(json.loads(out)["clip_ids"], ["SNGS-001", "SNGS-002"])
        for start, end in self.members.values():
            self.assertFalse(any(a < end and start < b for a, b in self.reads))

    def test_remote_inspection_skips_frame_and_other_label_bytes(self):
        status, out, err = self.run_remote("--clip", "SNGS-001")
        self.assertEqual(status, 0, err)
        self.assertEqual(json.loads(out)["label"]["image_count"], 0)
        for name in ("SNGS-001/img1/000001.jpg", "SNGS-002/Labels-GameState.json"):
            start, end = self.members[name]
            self.assertFalse(any(a < end and start < b for a, b in self.reads))

    def test_ignored_or_mismatched_range_is_rejected_before_reading_body(self):
        for fault in ("ignored", "wrong", "size"):
            with self.subTest(fault=fault):
                status, out, err = self.run_remote(fault=fault)
                self.assertNotEqual(status, 0)
                self.assertIn("range", err.lower())
                self.assertEqual(out, "")
                self.assertEqual(self.body_reads, [])

    def test_truncated_partial_response_fails(self):
        status, out, err = self.run_remote(fault="short")
        self.assertNotEqual(status, 0)
        self.assertIn("short", err.lower())
        self.assertEqual(out, "")

    def test_read_to_end_cannot_request_the_full_remote_archive(self):
        from football_audit.remote import RangeReader

        with RangeReader("https://example.invalid/archive.zip", 11_169_497_921) as reader:
            with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected request")):
                with self.assertRaisesRegex(ValueError, "budget"):
                    reader.read(None)

    def test_range_reader_obeys_file_object_state_and_seek_errors(self):
        from football_audit.remote import RangeReader

        reader = RangeReader("https://example.invalid/archive.zip", len(self.data))
        self.assertTrue(reader.readable())
        with self.assertRaises(ValueError):
            reader.seek(0, 99)
        reader.close()
        with self.assertRaises(ValueError):
            reader.tell()
        with patch("urllib.request.urlopen", side_effect=AssertionError("must not request")):
            with self.assertRaises(ValueError):
                reader.read(1)
