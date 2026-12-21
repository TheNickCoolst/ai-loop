"""Unit tests for the modules split out of loop.py, plus re-export checks."""

import http.client
import io
import json
import os
import sys
import types
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import llm_client  # noqa: E402
import loop  # noqa: E402
import repair_prompts  # noqa: E402
import report_utils  # noqa: E402
import rules_fixer  # noqa: E402

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


def _open_report(**overrides):
    report = {
        "ok": True, "error": None, "objects": ["Plate"], "dimensions": [1.0, 1.0, 1.0],
        "degenerate_faces": 0,
        "checks": {"has_mesh": True, "watertight": False, "no_loose_vertices": True,
                   "on_ground": True, "connected": True},
    }
    report.update(overrides)
    return report


class ReexportTests(unittest.TestCase):
    def test_loop_reexports_the_extracted_function_objects(self):
        self.assertIs(loop.rule_fix, rules_fixer.rule_fix)
        self.assertIs(loop.build_rule_block, rules_fixer.build_rule_block)
        self.assertIs(loop.floating_obj_moves, rules_fixer.floating_obj_moves)
        self.assertIs(loop.read_rule_state, rules_fixer.read_rule_state)
        self.assertIs(loop.chat_completion, llm_client.chat_completion)
        self.assertIs(loop.extract_code, llm_client.extract_code)
        self.assertIs(loop.SYSTEM_PROMPT, repair_prompts.SYSTEM_PROMPT)
        self.assertIs(loop.format_layout_prompt, repair_prompts.format_layout_prompt)
        self.assertIs(loop.passed, report_utils.passed)
        self.assertIs(loop.signature, report_utils.signature)
        self.assertIs(loop.print_round, report_utils.print_round)
        self.assertEqual(loop.RULE_BEGIN, rules_fixer.RULE_BEGIN)
        self.assertEqual(loop.RULE_END, rules_fixer.RULE_END)
        self.assertEqual(loop.RULE_STATE_PREFIX, rules_fixer.RULE_STATE_PREFIX)


class RulesFixerModuleTests(unittest.TestCase):
    def test_rule_fix_repairs_open_mesh_directly(self):
        new_text, desc = rules_fixer.rule_fix(SCRIPT, _open_report(), 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("SOLIDIFY", new_text)
        self.assertIn(rules_fixer.RULE_STATE_PREFIX, new_text)
        state = rules_fixer.read_rule_state(new_text)
        self.assertTrue(state["solidify"])
        self.assertIn("Solidify", desc)

    def test_block_strip_and_state_roundtrip(self):
        block = rules_fixer.build_rule_block(
            cleanup=True, solidify=False, scale=False, target_size=1.0,
            floating=[{"objects": ["Top"], "delta": [0.0, 0.0, -0.2]}],
        )
        combined = SCRIPT + block
        state = rules_fixer.read_rule_state(combined)
        self.assertEqual(state["moves"], [[["Top"], [0.0, 0.0, -0.2]]])
        self.assertTrue(state["cleanup"])
        self.assertFalse(state["solidify"])
        cleaned = rules_fixer.strip_rule_block(combined)
        self.assertNotIn(rules_fixer.RULE_BEGIN, cleaned)
        self.assertEqual(rules_fixer.read_rule_state(cleaned), {})

    def test_rule_state_is_strict_json_and_float_helpers_use_cli_util(self):
        nan_line = '{"cleanup": true, "target_size": NaN, "moves": []}'
        nan_text = (SCRIPT + "\n" + rules_fixer.RULE_BEGIN + "\n"
                    + rules_fixer.RULE_STATE_PREFIX + nan_line + "\n" + rules_fixer.RULE_END + "\n")
        self.assertEqual(rules_fixer.read_rule_state(nan_text), {})
        string_target = '{"cleanup": true, "target_size": "2.0"}'
        string_text = (SCRIPT + "\n" + rules_fixer.RULE_BEGIN + "\n"
                       + rules_fixer.RULE_STATE_PREFIX + string_target + "\n" + rules_fixer.RULE_END + "\n")
        state = rules_fixer.read_rule_state(string_text)
        self.assertTrue(state["cleanup"])
        self.assertNotIn("target_size", state)
        self.assertIsNone(rules_fixer._positive_float(float("nan")))
        self.assertIsNone(rules_fixer._positive_float("2.0"))
        self.assertIsNone(rules_fixer._positive_float(True))
        self.assertEqual(rules_fixer._positive_float(2), 2.0)
        self.assertEqual(rules_fixer._finite_float(float("inf"), 7.0), 7.0)
        self.assertEqual(rules_fixer._finite_float("2.5"), 0.0)
        self.assertEqual(rules_fixer._finite_float(True), 0.0)
        self.assertEqual(
            rules_fixer.merge_floating_moves([], [{"objects": ["Top"], "delta": ["1", 0, 0]}]), []
        )


class RepairPromptModuleTests(unittest.TestCase):
    def test_system_prompt_has_core_contract(self):
        self.assertIn("Orientation check", repair_prompts.SYSTEM_PROMPT)
        self.assertIn("Answer with one fenced ```python code block", repair_prompts.SYSTEM_PROMPT)
        self.assertIn("read_factory_settings(use_empty=True)", repair_prompts.SYSTEM_PROMPT)

    def test_build_user_prompt_includes_all_sections(self):
        report = _open_report(
            judge={"matches": False, "score": 4, "problems": ["legs look too thin"], "fix": "make legs thicker"},
            layout={
                "z_min": 0.0, "z_max": 1.0, "height": 1.0, "ground_tolerance": 0.02,
                "below_ground": False, "floating": False,
                "support": {"evaluated": True, "inverted_support": True, "band_fraction": 0.15,
                            "bottom_area": 1.0, "bottom_parts": 1, "top_area": 0.01, "top_parts": 4},
                "floating_parts": [], "connectivity": {"evaluated": True}, "overlaps": [],
                "shells": [{"name": "Top", "bbox_min": [-0.5, -0.5, 0.0], "bbox_max": [0.5, 0.5, 0.06]}],
            },
            renders=["/tmp/front.png", "/tmp/right.png"],
        )
        prompt = repair_prompts.build_user_prompt(
            SCRIPT, report, task="a simple table", history=["Round 1: failed checks upright"],
        )
        self.assertIn("Task the model must match: a simple table", prompt)
        self.assertIn("Do not repeat these mistakes", prompt)
        self.assertIn("score 4/10", prompt)
        self.assertIn("legs look too thin", prompt)
        self.assertIn("make legs thicker", prompt)
        self.assertIn("UPSIDE DOWN", prompt)
        self.assertIn("/tmp/front.png", prompt)
        self.assertIn("Current build script:", prompt)
        self.assertIn(SCRIPT.strip(), prompt)
        self.assertIn("Write the complete corrected build script.", prompt)

    def test_build_user_prompt_without_task_history_judge_or_layout(self):
        prompt = repair_prompts.build_user_prompt(SCRIPT, _open_report())
        self.assertNotIn("Task the model must match", prompt)
        self.assertNotIn("Do not repeat these mistakes", prompt)
        self.assertNotIn("vision judge", prompt)
        self.assertNotIn("World-space layout", prompt)
        self.assertIn("Checks that must pass:", prompt)
        self.assertIn("Renders (for your information, not shown here): none", prompt)

    def test_normal_script_and_error_are_not_marked_truncated(self):
        prompt = repair_prompts.build_user_prompt(
            SCRIPT, _open_report(error="RuntimeError: boom")
        )
        self.assertNotIn("truncated", prompt)
        self.assertIn("RuntimeError: boom", prompt)
        self.assertIn(SCRIPT.strip(), prompt)

    def test_extremely_long_script_and_error_blocks_are_truncated_with_marker(self):
        long_script = "import bpy\n" + "x = 1\n" * (repair_prompts.MAX_SCRIPT_CHARS // 5 + 500)
        long_error = (
            "Traceback (most recent call last):\n"
            + "Error line\n" * (repair_prompts.MAX_ERROR_CHARS // 10 + 500)
        )
        report = _open_report(error=long_error, layout={
            "z_min": 0.0, "z_max": 1.0, "height": 1.0, "ground_tolerance": 0.02,
            "on_ground": True, "floating": False, "below_ground": False,
            "support": {"evaluated": True, "inverted_support": False, "band_fraction": 0.15,
                        "bottom_area": 0.1, "top_area": 0.2},
            "floating_parts": [], "connectivity": {"evaluated": True}, "overlaps": [], "shells": [],
        })
        prompt = repair_prompts.build_user_prompt(long_script, report)
        self.assertIn("build script truncated", prompt)
        self.assertIn("error truncated", prompt)
        self.assertIn("World-space layout measured by the harness", prompt)
        self.assertIn("lowest point z_min = 0.0 m", prompt)
        self.assertLess(len(prompt), len(long_script) + len(long_error))
        self.assertNotIn("Error line\n" * (repair_prompts.MAX_ERROR_CHARS // 10), prompt)


class LlmClientModuleTests(unittest.TestCase):
    def test_extract_code_direct(self):
        reply = "text\n```python\nimport bpy\nprint(1)\n```\nmore"
        self.assertEqual(llm_client.extract_code(reply), "import bpy\nprint(1)\n")
        self.assertIsNone(llm_client.extract_code("no code"))

    def _cfg(self):
        return {"url": "http://example.test/v1", "model": "test-model", "key": "secret-key"}

    def test_chat_completion_builds_request_and_parses_reply(self):
        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode("utf-8")

        def fake_urlopen(request, timeout=0):
            captured["url"] = request.full_url
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _Resp()

        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=fake_urlopen):
            content = llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(content, "hello")
        self.assertEqual(captured["url"], "http://example.test/v1/chat/completions")
        self.assertEqual(captured["headers"].get("Authorization"), "Bearer secret-key")
        self.assertEqual(captured["body"]["model"], "test-model")
        self.assertEqual(captured["body"]["messages"][0]["content"], "sys")
        self.assertEqual(captured["body"]["messages"][1]["content"], "user")
        self.assertEqual(captured["timeout"], 180)

    def test_chat_completion_invalid_json_raises_runtime_error(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return b"not json"

        with mock.patch.object(llm_client.urllib.request, "urlopen", return_value=_Resp()), \
                mock.patch.object(llm_client.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_missing_config_raises_before_any_request(self):
        for cfg in ({}, None, {"url": "http://x"}, {"url": "", "model": "m"}):
            with self.subTest(cfg=cfg):
                with mock.patch.object(llm_client.urllib.request, "urlopen",
                                       side_effect=AssertionError("must not send")):
                    with self.assertRaises(RuntimeError) as ctx:
                        llm_client.chat_completion(cfg, "sys", "user")
                self.assertIn("LLM config needs a url and a model", str(ctx.exception))

    def test_timeout_is_retried_three_times(self):
        calls = {"n": 0}

        def fake_urlopen(request, timeout=0):
            calls["n"] += 1
            raise TimeoutError("timed out")

        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=fake_urlopen), \
                mock.patch.object(llm_client.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(calls["n"], 3)
        self.assertIn("timed out", str(ctx.exception))

    def test_rate_limit_honors_retry_after_header(self):
        error = urllib.error.HTTPError(
            "http://example.test/v1/chat/completions", 429, "Too Many Requests",
            {"Retry-After": "2"}, None,
        )

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return json.dumps({"choices": [{"message": {"content": "after wait"}}]}).encode("utf-8")

        replies = [error, _Resp()]

        def fake_urlopen(request, timeout=0):
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=fake_urlopen), \
                mock.patch.object(llm_client.time, "sleep") as sleep:
            content = llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(content, "after wait")
        sleep.assert_called_once_with(2.0)

    def test_timeout_then_success(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode("utf-8")

        replies = [TimeoutError("first timeout"), _Resp()]

        def fake_urlopen(request, timeout=0):
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=fake_urlopen), \
                mock.patch.object(llm_client.time, "sleep"):
            content = llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(content, "recovered")

    def test_http_protocol_error_is_retried_and_reported(self):
        calls = {"n": 0}

        def fake_urlopen(request, timeout=0):
            calls["n"] += 1
            raise http.client.BadStatusLine("broken status line")

        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=fake_urlopen), \
                mock.patch.object(llm_client.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(calls["n"], 3)
        self.assertIn("LLM endpoint failed", str(ctx.exception))

    def test_invalid_utf8_in_reply_is_replaced(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return b'{"choices": [{"message": {"content": "ok \xff done"}}]}'

        with mock.patch.object(llm_client.urllib.request, "urlopen", return_value=_Resp()):
            content = llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertEqual(content, "ok \ufffd done")

    def test_non_http_urls_are_rejected_before_request(self):
        for url in ("ftp://example.test/v1", "file:///tmp/model.py", "example.test/v1",
                    "http://", "https://"):
            with self.subTest(url=url):
                cfg = {"url": url, "model": "m"}
                with mock.patch.object(llm_client.urllib.request, "urlopen",
                                       side_effect=AssertionError("must not send")):
                    with self.assertRaises(RuntimeError) as ctx:
                        llm_client.chat_completion(cfg, "sys", "user")
                self.assertIn("http or https", str(ctx.exception))

    def test_bad_temperature_and_max_tokens_are_rejected_before_request(self):
        for temperature in (float("nan"), float("inf"), float("-inf"), True, "0.1", None):
            with self.subTest(temperature=temperature):
                with mock.patch.object(llm_client.urllib.request, "urlopen",
                                       side_effect=AssertionError("must not send")):
                    with self.assertRaises(RuntimeError) as ctx:
                        llm_client.chat_completion(
                            self._cfg(), "sys", "user", temperature=temperature
                        )
                self.assertIn("temperature", str(ctx.exception))
        for max_tokens in (0, -1, 1.5, "10", True, None):
            with self.subTest(max_tokens=max_tokens):
                with mock.patch.object(llm_client.urllib.request, "urlopen",
                                       side_effect=AssertionError("must not send")):
                    with self.assertRaises(RuntimeError) as ctx:
                        llm_client.chat_completion(self._cfg(), "sys", "user", max_tokens=max_tokens)
                self.assertIn("max_tokens", str(ctx.exception))

    def test_oversized_reply_is_reported_not_truncated(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return b"x" * (llm_client.MAX_REPLY_BYTES + 1)

        with mock.patch.object(llm_client.urllib.request, "urlopen", return_value=_Resp()):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_completion(self._cfg(), "sys", "user")
        self.assertIn("too large", str(ctx.exception))

    def test_http_error_body_is_included_and_truncated(self):
        error = urllib.error.HTTPError(
            "http://example.test/v1/chat/completions", 400, "Bad Request", {},
            io.BytesIO(b"y" * 5000),
        )
        with mock.patch.object(llm_client.urllib.request, "urlopen", side_effect=error), \
                mock.patch.object(llm_client.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_completion(self._cfg(), "sys", "user")
        message = str(ctx.exception)
        self.assertIn("HTTP 400", message)
        self.assertIn("Bad Request", message)
        self.assertIn("y" * 100, message)
        self.assertLess(message.count("y"), llm_client.MAX_ERROR_BODY_CHARS + 1)

    def test_empty_or_whitespace_content_is_rejected(self):
        class _Resp:
            def __init__(self, reply):
                self.reply = reply

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return self.reply

        for content in ("", "   \n"):
            with self.subTest(content=content):
                reply = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
                with mock.patch.object(llm_client.urllib.request, "urlopen", return_value=_Resp(reply)):
                    with self.assertRaises(RuntimeError) as ctx:
                        llm_client.chat_completion(self._cfg(), "sys", "user")
                self.assertIn("could not read the LLM reply", str(ctx.exception))
                self.assertIn("empty", str(ctx.exception))


class ReportUtilsModuleTests(unittest.TestCase):
    def _report(self, **overrides):
        report = {
            "ok": True, "error": None, "checks": {"has_mesh": True, "watertight": True},
            "warnings": [], "dimensions": [1.0, 1.0, 1.0],
        }
        report.update(overrides)
        return report

    def test_passed_and_signature(self):
        self.assertTrue(report_utils.passed(self._report()))
        self.assertFalse(report_utils.passed(self._report(ok=False)))
        self.assertFalse(report_utils.passed(self._report(error="boom")))
        self.assertFalse(report_utils.passed(self._report(checks={"watertight": False})))
        first = report_utils.signature(self._report())
        self.assertEqual(first, report_utils.signature(self._report()))
        self.assertNotEqual(first, report_utils.signature(self._report(warnings=["changed"])))

    def test_passed_rejects_malformed_or_empty_checks(self):
        for report in (None, [], "x", 7, {}, {"ok": True}, {"ok": True, "checks": None},
                       {"ok": True, "checks": ["x"]}, {"ok": True, "checks": {}},
                       {"ok": True, "error": ["bad"], "checks": {"watertight": True}}):
            with self.subTest(report=report):
                self.assertFalse(report_utils.passed(report))

    def test_signature_is_strict_json_safe_for_non_finite_and_odd_values(self):
        odd = object()
        report = self._report(
            checks={"watertight": True, "extra": odd},
            warnings=[float("nan")], dimensions=[float("inf"), "bad", None],
            error=123, layout={"z_min": float("-inf"), "support": "bad",
                               "floating_parts": [{"name": float("nan")}, "bad"]},
        )
        signature = report_utils.signature(report)
        self.assertEqual(len(signature), 40)
        self.assertEqual(signature, report_utils.signature(report))
        self.assertEqual(report_utils.signature(None), report_utils.signature({}))

    def test_print_round_output(self):
        report = self._report(
            non_manifold_edges=0, loose_parts=1,
            layout={"z_min": 0.0, "z_max": 1.0, "on_ground": True, "overlaps": [],
                    "support": {"inverted_support": False}, "floating_parts": []},
        )
        with redirect_stdout(io.StringIO()) as out:
            report_utils.print_round(1, 2, report, fix_desc="LLM rewrote the script")
        text = out.getvalue()
        self.assertIn("Round 1/2: PASS", text)
        self.assertIn("on ground: yes", text)
        self.assertIn("fix: LLM rewrote the script", text)

    def test_print_round_failed_with_judge(self):
        report = self._report(checks={"watertight": False}, dimensions=[1.0, 1.0, 0.5])
        verdict = {"matches": False, "score": 4, "problems": ["thin legs"], "fix": "thicker"}
        with redirect_stdout(io.StringIO()) as out:
            report_utils.print_round(2, 3, report, verdict=verdict, judge_ok=False, fix_reason="no rule matches")
        text = out.getvalue()
        self.assertIn("Round 2/3: FAIL (watertight)", text)
        self.assertIn("judge: FAIL  score=4/10", text)
        self.assertIn("problem: thin legs", text)
        self.assertIn("judge fix: thicker", text)
        self.assertIn("stop: no rule matches", text)


if __name__ == "__main__":
    unittest.main()
