"""Robustness tests for judge.py: verdict parsing, odd fields and HTTP failures."""

import io
import json
import os
import re
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import judge  # noqa: E402

VALID_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17
             + b"\x00\x00\x00\x00IEND\xaeB`\x82")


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
        self.assertIsNone(judge.parse_verdict(None))
        self.assertIsNone(judge.parse_verdict(123))
        self.assertIsNone(judge.parse_verdict(["x"]))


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
                    handle.write(VALID_PNG)
                paths = [render]
            with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen), \
                    mock.patch.object(judge.time, "sleep"):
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

    def test_non_list_render_paths_returns_error(self):
        verdict = judge.judge_renders("a mug", 123, "http://x/v1", "vision")
        self.assertIn("render paths must be a list", verdict["error"])

    def test_missing_url_or_model_returns_error(self):
        verdict = judge.judge_renders("a mug", ["x.png"], "", "vision")
        self.assertIn("judge needs a url and a model", verdict["error"])
        verdict = judge.judge_renders("a mug", ["x.png"], "http://x/v1", "")
        self.assertIn("judge needs a url and a model", verdict["error"])

    def test_non_finite_layout_facts_are_not_shown_in_prompt(self):
        layout = {
            "on_ground": False, "z_min": float("nan"), "z_max": float("inf"),
            "support": {"inverted_support": True},
            "floating_parts": [{"name": "Top", "gap": float("inf"), "move": "move Top"}],
            "overlaps": [],
        }
        prompt = judge.judge_prompt_for("a table", layout)
        self.assertIn("on_ground: no", prompt)
        self.assertNotIn("lowest point z_min", prompt)
        self.assertIsNone(re.search(r"(?i)\b(nan|inf)\b", prompt))

    def test_retries_transient_errors_and_retry_after_then_succeeds(self):
        replies = [
            urllib.error.HTTPError(
                "http://x", 429, "Too Many Requests", {"Retry-After": "2"}, None
            ),
            urllib.error.HTTPError("http://x", 503, "Down", {}, None),
            _content_response(""),
            _FakeResponse(b"not json"),
            _content_response('{"matches": true, "score": 9, "problems": [], "fix": ""}'),
        ]
        calls = {"n": 0}

        def fake_urlopen(request, timeout=0):
            item = replies.pop(0)
            calls["n"] += 1
            if isinstance(item, Exception):
                raise item
            return item

        with tempfile.TemporaryDirectory() as tmp:
            render = os.path.join(tmp, "front.png")
            with open(render, "wb") as handle:
                handle.write(VALID_PNG)
            with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen), \
                    mock.patch.object(judge.time, "sleep") as sleep:
                verdict = judge.judge_renders("a mug", [render], "http://x/v1", "vision", key="k")
        self.assertIsNone(verdict["error"])
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 9)
        self.assertEqual(calls["n"], 5)
        self.assertEqual(sleep.call_args_list[0].args[0], 2.0)
        self.assertEqual(sleep.call_count, 4)

    def test_non_retryable_http_error_stops_immediately(self):
        calls = {"n": 0}

        def fake_urlopen(request, timeout=0):
            calls["n"] += 1
            raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, None)

        verdict = self._call(fake_urlopen)
        self.assertIn("judge endpoint failed", verdict["error"])
        self.assertEqual(calls["n"], 1)

    def test_non_string_description_does_not_crash(self):
        prompt = judge.judge_prompt_for(123, None)
        self.assertIn("do NOT ask for a hollow interior", prompt)
        verdict = judge.judge_renders(None, 42, "http://x/v1", "vision")
        self.assertIn("error", verdict)

    def test_empty_damaged_and_non_png_render_files_are_rejected(self):
        def fake_urlopen(request, timeout=0):
            raise AssertionError("must not send a request")

        cases = [
            (b"", "empty"),
            (b"not a png", "not a PNG"),
            (VALID_PNG[:-2], "damaged or truncated"),
            (b"\x89PNG\r\n\x1a\n" + b"\x00" * 10, "damaged or truncated"),
        ]
        for raw, expected in cases:
            with self.subTest(expected=expected, length=len(raw)):
                with tempfile.TemporaryDirectory() as tmp:
                    render = os.path.join(tmp, "front.png")
                    with open(render, "wb") as handle:
                        handle.write(raw)
                    verdict = self._call(fake_urlopen, paths=[render])
                self.assertIn("could not read render", verdict["error"])
                self.assertIn(expected, verdict["error"])


class JudgeCliTests(unittest.TestCase):
    def _make_renders(self, tmp):
        renders = os.path.join(tmp, "renders")
        os.makedirs(renders)
        for name in ("front", "right", "back", "iso"):
            with open(os.path.join(renders, name + ".png"), "wb") as handle:
                handle.write(VALID_PNG)
        return renders

    def _run(self, argv, fake_urlopen=None, env=None):
        env = env if env is not None else {
            "BLENDER_AI_VISION_URL": "", "BLENDER_AI_VISION_MODEL": "",
        }
        patches = [
            mock.patch.object(judge.sys, "argv", ["judge.py", *argv]),
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(judge.time, "sleep"),
        ]
        if fake_urlopen is not None:
            patches.append(mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen))
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            for patcher in patches:
                patcher.start()
            try:
                try:
                    code = judge.main()
                except SystemExit as exc:
                    code = exc
            finally:
                for patcher in reversed(patches):
                    patcher.stop()
        return code, out.getvalue(), None, err.getvalue()

    def _url_args(self, renders, extra=()):
        return ["a mug", renders, "--url", "http://x/v1", "--model", "vision", *extra]

    def test_json_success_prints_only_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            content = '{"matches": true, "score": 8, "problems": [], "fix": ""}'
            code, out, _, _ = self._run(
                self._url_args(renders, ("--json",)),
                lambda request, timeout=0: _content_response(content),
            )
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "judge")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["message"], "PASS")
        self.assertEqual(summary["model"], "vision")
        self.assertEqual(summary["render_count"], 4)
        self.assertTrue(summary["matches"])
        self.assertEqual(summary["score"], 8)
        self.assertEqual(summary["problems"], [])
        self.assertEqual(summary["verdict"]["model"], "vision")
        self.assertNotIn("Set --url", out)

    def test_json_missing_url_or_model_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            code, out, _, _ = self._run(["a mug", renders, "--json"])
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["config"])
        self.assertIn("Set --url and --model", summary["error"])

    def test_non_json_missing_config_is_json_error_not_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            code, out, _, _ = self._run(["a mug", renders])
        self.assertEqual(code, 1)
        self.assertNotIsInstance(code, SystemExit)
        self.assertIn("Set --url and --model", json.loads(out)["error"])

    def test_json_broken_report_json_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            report = os.path.join(tmp, "report.json")
            with open(report, "w", encoding="utf-8") as handle:
                handle.write('{"layout": ')
            code, out, _, _ = self._run(self._url_args(renders, ("--json", "--report", report)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["report"])
        self.assertIn("report is not valid JSON", summary["error"])

    def test_json_non_utf8_report_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            report = os.path.join(tmp, "report.json")
            with open(report, "wb") as handle:
                handle.write(b"\xff\xfe not utf8")
            code, out, _, _ = self._run(self._url_args(renders, ("--json", "--report", report)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["report"])
        self.assertIn("report is not valid UTF-8", summary["error"])

    def test_json_missing_report_file_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            missing = os.path.join(tmp, "missing.json")
            code, out, _, _ = self._run(self._url_args(renders, ("--json", "--report", missing)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["report"])
        self.assertIn("could not read report", summary["error"])

    def test_json_report_must_be_an_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            report = os.path.join(tmp, "report.json")
            with open(report, "w", encoding="utf-8") as handle:
                handle.write("[]")
            code, out, _, _ = self._run(self._url_args(renders, ("--json", "--report", report)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertIn("report must be a JSON object", summary["error"])

    def test_json_report_layout_must_be_an_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            report = os.path.join(tmp, "report.json")
            with open(report, "w", encoding="utf-8") as handle:
                handle.write('{"layout": []}')
            code, out, _, _ = self._run(self._url_args(renders, ("--json", "--report", report)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertIn("layout", summary["error"])

    def test_json_valid_report_layout_goes_into_prompt(self):
        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _content_response('{"matches": true, "score": 9, "problems": [], "fix": ""}')

        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            report = os.path.join(tmp, "report.json")
            with open(report, "w", encoding="utf-8") as handle:
                json.dump({"layout": {
                    "on_ground": False, "z_min": 1.0, "z_max": 2.0,
                    "support": {"inverted_support": False}, "floating_parts": [], "overlaps": [],
                }}, handle)
            code, out, _, _ = self._run(
                self._url_args(renders, ("--json", "--report", report)), fake_urlopen,
            )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])
        system = captured["payload"]["messages"][0]["content"]
        self.assertIn("Measured geometry facts", system)
        self.assertIn("on_ground: no", system)

    def test_json_missing_render_folder_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing-renders")
            code, out, _, _ = self._run(self._url_args(missing, ("--json",)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["renders"])
        self.assertIn("renders folder not found", summary["error"])

    def test_json_missing_render_file_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = os.path.join(tmp, "renders")
            os.makedirs(renders)
            for name in ("front", "right", "back"):
                with open(os.path.join(renders, name + ".png"), "wb") as handle:
                    handle.write(b"png")
            code, out, _, _ = self._run(self._url_args(renders, ("--json",)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["renders"])
        self.assertIn("missing render files", summary["error"])
        self.assertIn("iso.png", summary["error"])

    def test_json_empty_render_file_is_clean_json_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            with open(os.path.join(renders, "front.png"), "wb"):
                pass
            code, out, _, _ = self._run(self._url_args(renders, ("--json",)))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["renders"])
        self.assertIn("empty", summary["error"])

    def test_json_endpoint_timeout_is_clean_json(self):
        def fake_urlopen(request, timeout=0):
            raise TimeoutError("timed out")

        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            code, out, _, _ = self._run(self._url_args(renders, ("--json",)), fake_urlopen)
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["judge"])
        self.assertIn("judge endpoint failed", summary["error"])
        self.assertIn("timed out", summary["error"])

    def test_json_reply_without_verdict_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = self._make_renders(tmp)
            code, out, _, _ = self._run(
                self._url_args(renders, ("--json",)),
                lambda request, timeout=0: _content_response("I cannot decide."),
            )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["judge"])
        self.assertIn("no JSON verdict", summary["error"])


if __name__ == "__main__":
    unittest.main()
