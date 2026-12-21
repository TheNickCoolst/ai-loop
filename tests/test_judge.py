"""Robustness tests for judge.py: verdict parsing, odd fields and HTTP failures."""

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import judge  # noqa: E402


class ParseVerdictNormalizationTests(unittest.TestCase):
    def _parse(self, **fields):
        return judge.parse_verdict(json.dumps(fields))

    def test_fenced_json_with_trailing_comma_is_accepted(self):
        reply = 'Sure:\n```json\n{"matches": true, "score": 8, "problems": [], "fix": "",}\n```\n'
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 8)

    def test_raw_json_with_trailing_comma_is_accepted(self):
        reply = 'Verdict: {"matches": false, "score": 3, "problems": ["too thin"], "fix": "thicker",}'
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertFalse(verdict["matches"])
        self.assertEqual(verdict["score"], 3)
        self.assertEqual(verdict["problems"], ["too thin"])
        self.assertEqual(verdict["fix"], "thicker")

    def test_scores_are_coerced_and_clamped(self):
        cases = [
            ("9", 9), (" 10 ", 10), (7.6, 8), (3.2, 3),
            (-4, 0), (42, 10), ("abc", 0), (None, 0), (True, 0),
            (float("nan"), 0), (float("inf"), 0),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                verdict = self._parse(matches=True, score=raw)
                self.assertEqual(verdict["score"], expected)

    def test_missing_score_defaults_to_zero(self):
        verdict = self._parse(matches=True)
        self.assertEqual(verdict["score"], 0)

    def test_matches_accepts_bool_and_boolean_strings(self):
        cases = [("false", False), ("true", True), ("yes", True), ("0", False),
                 (0, False), (1, True), (None, False)]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                verdict = self._parse(matches=raw)
                self.assertEqual(verdict["matches"], expected)

    def test_problems_are_normalized_to_a_short_string_list(self):
        self.assertEqual(self._parse(matches=True, problems="legs look thin")["problems"], ["legs look thin"])
        self.assertEqual(self._parse(matches=True, problems="")["problems"], [])
        self.assertEqual(self._parse(matches=True, problems=None)["problems"], [])
        self.assertEqual(self._parse(matches=True, problems=[1, None, "bad"])["problems"], ["1", "bad"])
        self.assertEqual(self._parse(matches=True, problems=5)["problems"], ["5"])
        many = [f"p{i}" for i in range(10)]
        self.assertEqual(len(self._parse(matches=True, problems=many)["problems"]), 6)

    def test_fix_is_always_a_string(self):
        self.assertEqual(self._parse(matches=True, fix=None)["fix"], "")
        self.assertEqual(self._parse(matches=True, fix=42)["fix"], "42")
        self.assertEqual(self._parse(matches=True, fix="do x")["fix"], "do x")

    def test_unknown_fields_are_ignored(self):
        verdict = judge.parse_verdict('{"extra": {"a": 1}, "matches": true, "score": 7}')
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 7)
        self.assertEqual(verdict["problems"], [])
        self.assertEqual(verdict["fix"], "")

    def test_garbage_without_matches_key_still_returns_none(self):
        self.assertIsNone(judge.parse_verdict("```json\n{\"score\": 9}\n```"))
        self.assertIsNone(judge.parse_verdict("```json\n{broken\n```"))
        self.assertIsNone(judge.parse_verdict("I see a mug."))


class _FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, *args):
        return self.body


def _content_response(content):
    return _FakeResponse(json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"))


class JudgeRendersRobustnessTests(unittest.TestCase):
    def _call(self, fake_urlopen, paths=None):
        with tempfile.TemporaryDirectory() as tmp:
            if paths is None:
                render = os.path.join(tmp, "front.png")
                with open(render, "wb") as handle:
                    handle.write(b"\x89PNG\r\n\x1a\nfake")
                paths = [render]
            with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen):
                return judge.judge_renders("a mug", paths, "http://x/v1", "vision", key="k")

    def test_fenced_verdict_with_odd_fields_is_normalized(self):
        content = '```json\n{"matches": "true", "score": "11", "problems": "legs thin", "fix": null,}\n```'
        verdict = self._call(lambda request, timeout=0: _content_response(content))
        self.assertIsNone(verdict["error"])
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 10)
        self.assertEqual(verdict["problems"], ["legs thin"])
        self.assertEqual(verdict["fix"], "")
        self.assertEqual(verdict["model"], "vision")

    def test_invalid_score_does_not_break_the_verdict(self):
        content = '{"matches": true, "score": "excellent", "problems": [], "fix": ""}'
        verdict = self._call(lambda request, timeout=0: _content_response(content))
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 0)

    def test_timeout_returns_error_dict(self):
        def fake_urlopen(request, timeout=0):
            raise TimeoutError("timed out")

        verdict = self._call(fake_urlopen)
        self.assertIn("judge endpoint failed", verdict["error"])
        self.assertIn("timed out", verdict["error"])

    def test_http_error_returns_error_dict(self):
        def fake_urlopen(request, timeout=0):
            raise urllib.error.HTTPError("http://x/v1/chat/completions", 503, "Down", {}, None)

        verdict = self._call(fake_urlopen)
        self.assertIn("judge endpoint failed", verdict["error"])
        self.assertIn("503", verdict["error"])

    def test_broken_json_body_returns_error_dict(self):
        verdict = self._call(lambda request, timeout=0: _FakeResponse(b"<html>bad gateway</html>"))
        self.assertIn("could not read judge reply", verdict["error"])

    def test_non_utf8_body_is_decoded_with_replacement(self):
        body = b'{"choices": [{"message": {"content": "bad \xff bytes"}}]}'
        verdict = self._call(lambda request, timeout=0: _FakeResponse(body))
        self.assertIn("judge reply had no JSON verdict", verdict["error"])
        self.assertIn("\ufffd", verdict["error"])

    def test_non_string_render_path_returns_error_without_request(self):
        def fake_urlopen(request, timeout=0):
            raise AssertionError("must not send a request")

        verdict = self._call(fake_urlopen, paths=[123])
        self.assertIn("could not read render", verdict["error"])

    def test_missing_choices_or_non_text_reply_returns_error(self):
        body = _FakeResponse(json.dumps({"choices": []}).encode("utf-8"))
        verdict = self._call(lambda request, timeout=0: body)
        self.assertIn("could not read judge reply", verdict["error"])


if __name__ == "__main__":
    unittest.main()
