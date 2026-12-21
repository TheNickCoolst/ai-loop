"""Unit tests for the shared cli_util strict JSON/UTF-8 helpers."""

import contextlib
import email.utils
import importlib.util
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone


def _load(name, filename):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli_util = _load("ai_cli_util_tests", "cli_util.py")


class CliUtilTests(unittest.TestCase):
    def test_as_text_replaces_bad_bytes_and_keeps_strings(self):
        self.assertEqual(cli_util._as_text(b"ok \xff"), "ok \ufffd")
        self.assertEqual(cli_util._as_text("plain"), "plain")
        self.assertEqual(cli_util._as_text(None), "")

    def test_reject_constant_and_nonfinite_and_json_safe(self):
        with self.assertRaises(ValueError):
            cli_util._reject_constant("NaN")
        self.assertTrue(cli_util._has_nonfinite({"a": [1.0, float("inf")]}))
        self.assertTrue(cli_util._has_nonfinite([float("nan")]))
        self.assertFalse(cli_util._has_nonfinite({"a": [1, "x", None]}))
        safe = cli_util._json_safe({"a": [float("nan"), 2.5], "b": float("-inf"), "c": "ok"})
        self.assertEqual(safe, {"a": [None, 2.5], "b": None, "c": "ok"})
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            cli_util.print_json({"x": float("nan"), "y": 1})
        self.assertEqual(json.loads(stream.getvalue()), {"x": None, "y": 1})

    def test_decode_json_accepts_objects_and_lists_and_rejects_strict_errors(self):
        self.assertEqual(cli_util.decode_json('{"a": 1}'), {"a": 1})
        self.assertEqual(cli_util.decode_json("[1, 2]"), [1, 2])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cli_util.decode_json('{"a": NaN}')
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cli_util.decode_json('{"a": Infinity}')
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cli_util.decode_json('{"a": 1e999}')
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            cli_util.decode_json("[]", require_object=True)
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            cli_util.decode_json("{broken")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            cli_util.decode_json(None)

    def test_utf8_text_roundtrip_and_strict_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "text.txt")
            self.assertIsNone(cli_util.write_utf8_text(path, "hello \u00e4\n"))
            self.assertEqual(cli_util.read_utf8_text(path), "hello \u00e4\n")
            with open(path, "wb") as handle:
                handle.write(b"\xff\xfe bad")
            with self.assertRaises(UnicodeDecodeError):
                cli_util.read_utf8_text(path)
            with self.assertRaises(UnicodeEncodeError):
                cli_util.write_utf8_text(os.path.join(tmp, "bad.txt"), "bad \ud800")

    def test_json_read_and_write_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            self.assertIsNone(cli_util.write_utf8_json(path, {"ok": True, "n": 1.5}))
            self.assertEqual(cli_util.read_utf8_json(path), {"ok": True, "n": 1.5})
            with open(path, encoding="utf-8") as handle:
                self.assertNotIn("\n\n", handle.read())
            with self.assertRaises(ValueError):
                cli_util.write_utf8_json(os.path.join(tmp, "nan.json"), {"x": float("nan")})
            self.assertFalse(os.path.exists(os.path.join(tmp, "nan.json")))
            self.assertIsNone(cli_util.write_utf8_json(
                path, {"x": float("inf")}, sanitize=True, trailing_newline=True
            ))
            with open(path, encoding="utf-8") as handle:
                raw = handle.read()
            self.assertTrue(raw.endswith("\n"))
            self.assertEqual(json.loads(raw), {"x": None})
            with open(path, "wb") as handle:
                handle.write(b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                cli_util.read_utf8_json(path)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"x": NaN}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                cli_util.read_utf8_json(path)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("[]")
            with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                cli_util.read_utf8_json(path, require_object=True)
            with self.assertRaises(OSError):
                cli_util.read_utf8_json(os.path.join(tmp, "missing.json"))

    def test_png_problem_detects_empty_non_png_and_truncated_files(self):
        valid = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17 + b"\x00\x00\x00\x00IEND\xaeB`\x82"
        self.assertIsNone(cli_util.png_problem(valid))
        self.assertEqual(cli_util.png_problem(b""), "empty")
        self.assertEqual(cli_util.png_problem(b"not a png"), "not a PNG")
        self.assertEqual(cli_util.png_problem(valid[:24]), "damaged or truncated")
        self.assertEqual(cli_util.png_problem(valid[:-4]), "damaged or truncated")
        self.assertEqual(cli_util.png_problem(None), "empty")

    def test_retry_after_seconds_reads_seconds_dates_and_caps(self):
        exc = type("Exc", (), {"headers": {"Retry-After": "2.5"}})()
        self.assertEqual(cli_util.retry_after_seconds(exc), 2.5)
        self.assertEqual(cli_util.retry_after_seconds(exc, max_seconds=1.0), 1.0)
        date = email.utils.format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        dated = type("Exc", (), {"headers": {"Retry-After": date}})()
        seconds = cli_util.retry_after_seconds(dated)
        self.assertIsNotNone(seconds)
        self.assertTrue(20.0 <= seconds <= 35.0, seconds)
        self.assertEqual(cli_util.retry_after_seconds(type("Exc", (), {"headers": {}})(), 7.0), 7.0)
        self.assertIsNone(cli_util.retry_after_seconds(
            type("Exc", (), {"headers": {"Retry-After": "soon"}})(), None
        ))
        self.assertEqual(cli_util.retry_after_seconds(
            type("Exc", (), {"headers": {"Retry-After": "-5"}})(), None
        ), 0.0)
        self.assertIsNone(cli_util.retry_after_seconds(object(), None))

    def test_finite_number_and_validation_helpers(self):
        self.assertEqual(cli_util.finite_number("bad", 3.0), 3.0)
        self.assertEqual(cli_util.finite_number(float("nan"), 3.0), 3.0)
        self.assertEqual(cli_util.finite_number(2, 3.0), 2.0)
        self.assertIsNone(cli_util.finite_number(True, None))
        args = type("Args", (), {"res": 64})()
        cli_util.require_positive(args, ["res"])
        with self.assertRaises(SystemExit):
            cli_util.require_positive(type("Args", (), {"res": 0})(), ["res"])
        cli_util.require_range(args, "res", 1, 100)
        with self.assertRaises(SystemExit):
            cli_util.require_range(type("Args", (), {"res": 101})(), "res", 1, 100)


if __name__ == "__main__":
    unittest.main()
