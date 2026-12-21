"""Offline unit tests for from_text.py (no Blender or network needed)."""

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from_text = _load("ai_loop_from_text", "from_text.py")

CFG = {"url": "http://localhost:11434/v1", "model": "test-model", "key": "llm-key"}
GOOD_REPLY = "Here you go:\n```python\nimport bpy\nbpy.ops.mesh.primitive_cube_add()\n```\n"
GOOD_CODE = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


class SlugifyTests(unittest.TestCase):
    def test_lowercases_and_joins_words(self):
        self.assertEqual(from_text.slugify("A Red Mug with a Handle"), "a-red-mug-with-a-handle")

    def test_collapses_punctuation_and_spaces(self):
        self.assertEqual(from_text.slugify("  wooden   chair!!  "), "wooden-chair")

    def test_empty_or_symbols_only_becomes_model(self):
        self.assertEqual(from_text.slugify(""), "model")
        self.assertEqual(from_text.slugify("!!!"), "model")

    def test_truncates_to_forty_chars_without_trailing_dash(self):
        slug = from_text.slugify("word " * 20)
        self.assertLessEqual(len(slug), 40)
        self.assertFalse(slug.endswith("-"))
        self.assertNotIn("--", slug)

    def test_slug_is_always_safe_ascii(self):
        import re
        for text in ("Über Tasse 2", "🧊", "---", "A" * 100, "100% Holz"):
            with self.subTest(text=text):
                slug = from_text.slugify(text)
                self.assertRegex(slug, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                self.assertLessEqual(len(slug), 40)

    def test_non_text_input_becomes_model(self):
        self.assertEqual(from_text.slugify(None), "model")
        self.assertEqual(from_text.slugify(123), "123")


class GenerateScriptTests(unittest.TestCase):
    def _run(self, replies, attempts=3):
        calls = []

        def fake_chat(cfg, system, prompt):
            calls.append({"cfg": cfg, "system": system, "prompt": prompt})
            reply = replies[len(calls) - 1]
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(from_text.loop, "chat_completion", side_effect=fake_chat), \
                redirect_stdout(io.StringIO()):
            result = from_text.generate_script("a red mug", CFG, 1.0, attempts=attempts)
        return result, calls

    def test_success_on_first_attempt(self):
        (code, reason), calls = self._run([GOOD_REPLY])
        self.assertEqual(code, GOOD_CODE)
        self.assertIsNone(reason)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["cfg"], CFG)
        self.assertIn("a red mug", calls[0]["prompt"])
        self.assertIn("1.0", calls[0]["prompt"])

    def test_retries_after_runtime_error_then_succeeds(self):
        (code, reason), calls = self._run([RuntimeError("connection refused"), GOOD_REPLY])
        self.assertEqual(code, GOOD_CODE)
        self.assertIsNone(reason)
        self.assertEqual(len(calls), 2)
        # The retry keeps the same prompt; errors do not add the code-block hint.
        self.assertEqual(calls[0]["prompt"], calls[1]["prompt"])

    def test_runtime_error_on_every_attempt_returns_last_reason(self):
        (code, reason), calls = self._run(
            [RuntimeError("first"), RuntimeError("second"), RuntimeError("third")]
        )
        self.assertIsNone(code)
        self.assertEqual(reason, "third")
        self.assertEqual(len(calls), 3)

    def test_empty_reply_is_retried_with_prompt_hint(self):
        (code, reason), calls = self._run(["", "", GOOD_REPLY])
        self.assertEqual(code, GOOD_CODE)
        self.assertIsNone(reason)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("no valid Python code block", calls[0]["prompt"])
        self.assertIn("no valid Python code block", calls[1]["prompt"])
        self.assertIn("no valid Python code block", calls[2]["prompt"])

    def test_reply_without_code_gives_up(self):
        (code, reason), calls = self._run(["I cannot do that.", "Still no.", "Nope."])
        self.assertIsNone(code)
        self.assertEqual(reason, "the reply had no Python code")
        self.assertEqual(len(calls), 3)

    def test_empty_code_block_is_rejected(self):
        (code, reason), calls = self._run(["```python\n```", "```\n\n```"], attempts=2)
        self.assertIsNone(code)
        self.assertEqual(reason, "the reply had no Python code")
        self.assertEqual(len(calls), 2)

    def test_log_callback_receives_attempt_errors(self):
        lines = []
        replies = [RuntimeError("connection refused"), GOOD_REPLY]

        def fake_chat(cfg, system, prompt):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(from_text.loop, "chat_completion", side_effect=fake_chat), \
                redirect_stdout(io.StringIO()) as out:
            code, reason = from_text.generate_script("a mug", CFG, 1.0, log=lines.append)
        self.assertEqual(code, GOOD_CODE)
        self.assertIsNone(reason)
        self.assertEqual(lines, ["  attempt 1: connection refused"])
        self.assertEqual(out.getvalue(), "")


class WriteTextFileTests(unittest.TestCase):
    def test_writes_and_reports_open_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "note.txt")
            self.assertIsNone(from_text.write_text_file(path, "hello\n"))
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "hello\n")
            folder = os.path.join(tmp, "as_dir")
            os.makedirs(folder)
            error = from_text.write_text_file(folder, "x")
        self.assertIn("could not write", error)
        self.assertIn("as_dir", error)

    def test_invalid_unicode_and_non_text_report_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.txt")
            error = from_text.write_text_file(path, "bad \ud800 text")
        self.assertIsNotNone(error)
        self.assertIn("could not write", error)


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "out")
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def _argv(self, *extra):
        return ["from_text.py"] + list(extra)

    def _run_main(self, argv, code=GOOD_CODE, reason=None, run_rc=0):
        calls = {}

        def fake_run(cmd, *args, **kwargs):
            calls["cmd"] = cmd
            return mock.Mock(returncode=run_rc)

        with mock.patch.object(from_text.sys, "argv", argv), \
                mock.patch.object(from_text, "generate_script", return_value=(code, reason)), \
                mock.patch.object(from_text.subprocess, "run", side_effect=fake_run), \
                redirect_stdout(io.StringIO()):
            rc = from_text.main()
        return rc, calls

    def test_out_path_is_a_file_exits_with_clear_message(self):
        out_file = os.path.join(self.tmp.name, "not-a-folder")
        with open(out_file, "w", encoding="utf-8") as handle:
            handle.write("x")
        argv = ["from_text.py", "a mug", "--out", out_file,
                "--llm-url", CFG["url"], "--llm-model", CFG["model"]]
        with mock.patch.object(from_text.sys, "argv", argv), \
                mock.patch.object(from_text, "generate_script",
                                  side_effect=AssertionError("must not call the model")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                from_text.main()
        self.assertIn("cannot create output folder", str(ctx.exception))
        self.assertIn(out_file, str(ctx.exception))

    def test_missing_llm_config_exits_with_message(self):
        with mock.patch.object(from_text.sys, "argv", self._argv("a mug")), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                from_text.main()
        self.assertIn("BLENDER_AI_LLM_URL", str(ctx.exception))

    def test_env_supplies_llm_config(self):
        os.environ["BLENDER_AI_LLM_URL"] = "http://env-host/v1"
        os.environ["BLENDER_AI_LLM_MODEL"] = "env-model"
        rc, calls = self._run_main(self._argv("a mug", "--out", self.out))
        self.assertEqual(rc, 0)
        cmd = calls["cmd"]
        self.assertIn("http://env-host/v1", cmd)
        self.assertIn("env-model", cmd)

    def test_failed_generation_writes_request_but_no_start_script(self):
        rc, calls = self._run_main(
            self._argv("a mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"]),
            code=None, reason="the reply had no Python code",
        )
        self.assertEqual(rc, 1)
        self.assertNotIn("cmd", calls)
        with open(os.path.join(self.out, "request.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "a mug\n")
        self.assertFalse(os.path.exists(os.path.join(self.out, "start.py")))

    def test_success_writes_request_and_start_and_calls_loop(self):
        rc, calls = self._run_main(
            self._argv("a red mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"], "--llm-key", CFG["key"],
                       "--res", "64", "--samples", "2",
                       "--max-rounds", "3", "--target-size", "0.5"),
        )
        self.assertEqual(rc, 0)
        with open(os.path.join(self.out, "request.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "a red mug\n")
        start = os.path.join(self.out, "start.py")
        with open(start, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), GOOD_CODE)
        cmd = calls["cmd"]
        self.assertEqual(cmd[0], sys.executable)
        self.assertTrue(cmd[1].endswith("loop.py"))
        self.assertEqual(cmd[2], start)
        self.assertEqual(cmd[cmd.index("--out") + 1], self.out)
        self.assertEqual(cmd[cmd.index("--fixer") + 1], "llm")
        self.assertEqual(cmd[cmd.index("--task") + 1], "a red mug")
        self.assertEqual(cmd[cmd.index("--max-rounds") + 1], "3")
        self.assertEqual(cmd[cmd.index("--keep-rounds") + 1], "10")
        self.assertEqual(cmd[cmd.index("--target-size") + 1], "0.5")
        self.assertEqual(cmd[cmd.index("--res") + 1], "64")
        self.assertEqual(cmd[cmd.index("--samples") + 1], "2")
        self.assertEqual(cmd[cmd.index("--llm-url") + 1], CFG["url"])
        self.assertEqual(cmd[cmd.index("--llm-model") + 1], CFG["model"])
        self.assertEqual(cmd[cmd.index("--llm-key") + 1], CFG["key"])
        # No judge model: no judge flags.
        self.assertNotIn("--judge-model", cmd)
        self.assertNotIn("--judge-url", cmd)

    def test_loop_exit_code_is_propagated(self):
        rc, _ = self._run_main(
            self._argv("a mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"]),
            run_rc=1,
        )
        self.assertEqual(rc, 1)

    def test_default_out_uses_slug(self):
        with mock.patch.object(from_text, "HERE", self.tmp.name):
            rc, calls = self._run_main(
                self._argv("A Red Mug!", "--llm-url", CFG["url"],
                           "--llm-model", CFG["model"]),
            )
        self.assertEqual(rc, 0)
        expected = os.path.join(self.tmp.name, "out", "text-a-red-mug")
        self.assertTrue(os.path.isfile(os.path.join(expected, "start.py")))
        self.assertTrue(os.path.isfile(os.path.join(expected, "request.txt")))
        self.assertEqual(calls["cmd"][calls["cmd"].index("--out") + 1], expected)

    def test_judge_key_falls_back_to_llm_key_and_url_to_llm_url(self):
        rc, calls = self._run_main(
            self._argv("a mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"], "--llm-key", CFG["key"],
                       "--judge-model", "vision-model"),
        )
        self.assertEqual(rc, 0)
        cmd = calls["cmd"]
        self.assertEqual(cmd[cmd.index("--judge-model") + 1], "vision-model")
        self.assertEqual(cmd[cmd.index("--judge-url") + 1], CFG["url"])
        self.assertEqual(cmd[cmd.index("--judge-key") + 1], CFG["key"])
        self.assertEqual(cmd[cmd.index("--min-score") + 1], "7")

    def test_judge_key_from_env_or_flag_overrides_llm_key(self):
        os.environ["BLENDER_AI_VISION_URL"] = "http://vision/v1"
        os.environ["BLENDER_AI_VISION_KEY"] = "env-vision-key"
        os.environ["BLENDER_AI_VISION_MODEL"] = "env-vision-model"
        rc, calls = self._run_main(
            self._argv("a mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"], "--llm-key", CFG["key"],
                       "--min-score", "8"),
        )
        cmd = calls["cmd"]
        self.assertEqual(cmd[cmd.index("--judge-model") + 1], "env-vision-model")
        self.assertEqual(cmd[cmd.index("--judge-url") + 1], "http://vision/v1")
        self.assertEqual(cmd[cmd.index("--judge-key") + 1], "env-vision-key")
        self.assertEqual(cmd[cmd.index("--min-score") + 1], "8")

        rc, calls = self._run_main(
            self._argv("a mug", "--out", self.out, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"], "--llm-key", CFG["key"],
                       "--judge-model", "vision-model",
                       "--judge-url", "http://flag/v1", "--judge-key", "flag-key"),
        )
        cmd = calls["cmd"]
        self.assertEqual(cmd[cmd.index("--judge-url") + 1], "http://flag/v1")
        self.assertEqual(cmd[cmd.index("--judge-key") + 1], "flag-key")

    def _run_json(self, argv, code=GOOD_CODE, reason=None, run_rc=0, run_stdout="",
                  run_stderr="", side_effect=None):
        calls = {}

        def fake_run(cmd, *args, **kwargs):
            calls["cmd"] = cmd
            calls["kwargs"] = kwargs
            if side_effect is not None:
                raise side_effect
            return mock.Mock(returncode=run_rc, stdout=run_stdout, stderr=run_stderr)

        with mock.patch.object(from_text.sys, "argv", argv), \
                mock.patch.object(from_text, "generate_script", return_value=(code, reason)), \
                mock.patch.object(from_text.subprocess, "run", side_effect=fake_run), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            try:
                rc = from_text.main()
            except SystemExit as exc:
                rc = exc
        return rc, out.getvalue(), err.getvalue(), calls

    def _json_argv(self, *extra):
        return self._argv("a red mug", "--out", self.out, "--llm-url", CFG["url"],
                          "--llm-model", CFG["model"], "--json", *extra)

    def test_json_success_prints_only_clean_json(self):
        rc, out, err, calls = self._run_json(
            self._json_argv(), run_stdout="loop log line\n", run_stderr="loop err line\n",
        )
        self.assertEqual(rc, 0)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "from_text")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["message"], "completed")
        self.assertEqual(summary["description"], "a red mug")
        self.assertEqual(summary["out_dir"], self.out)
        self.assertEqual(summary["model"], CFG["model"])
        self.assertIsNone(summary["judge_model"])
        self.assertEqual(summary["loop_returncode"], 0)
        self.assertEqual(summary["start_script"], os.path.join(self.out, "start.py"))
        self.assertNotIn("Description:", out)
        self.assertNotIn("First script:", out)
        self.assertIn("Description: a red mug", err)
        self.assertIn("First script:", err)
        self.assertIn("loop log line", err)
        self.assertIn("loop err line", err)
        self.assertTrue(calls["kwargs"].get("capture_output"))
        self.assertTrue(calls["kwargs"].get("text"))

    def test_json_loop_failure_is_clean_json(self):
        rc, out, err, _ = self._run_json(self._json_argv(), run_rc=1)
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["loop"])
        self.assertEqual(summary["loop_returncode"], 1)
        self.assertEqual(summary["error"], "loop.py exited with code 1")
        self.assertNotIn("FAIL:", out)
        self.assertIn("Running check and repair loop...", err)

    def test_json_generation_failure_is_clean_json(self):
        rc, out, err, calls = self._run_json(
            self._json_argv(), code=None, reason="the reply had no Python code",
        )
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["generate"])
        self.assertIn("the reply had no Python code", summary["error"])
        self.assertIsNone(summary["start_script"])
        self.assertIsNone(summary["loop_returncode"])
        self.assertNotIn("cmd", calls)
        self.assertFalse(os.path.exists(os.path.join(self.out, "start.py")))
        with open(os.path.join(self.out, "request.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "a red mug\n")

    def test_json_missing_config_returns_json_error(self):
        rc, out, err, calls = self._run_json(self._argv("a mug", "--out", self.out, "--json"))
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "from_text")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["config"])
        self.assertIn("BLENDER_AI_LLM_URL", summary["error"])
        self.assertNotIn("cmd", calls)
        self.assertNotIn("FAIL:", out)

    def test_json_out_folder_error_is_clean_json(self):
        out_file = os.path.join(self.tmp.name, "not-a-folder")
        with open(out_file, "w", encoding="utf-8") as handle:
            handle.write("x")
        rc, out, _, calls = self._run_json(
            self._argv("a mug", "--out", out_file, "--llm-url", CFG["url"],
                       "--llm-model", CFG["model"], "--json"),
        )
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["output"])
        self.assertIn("cannot create output folder", summary["error"])
        self.assertNotIn("cmd", calls)

    def test_json_request_write_error_is_clean_json(self):
        os.makedirs(os.path.join(self.out, "request.txt"))
        rc, out, _, calls = self._run_json(self._json_argv())
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["output"])
        self.assertIn("could not write", summary["error"])
        self.assertIn("request.txt", summary["error"])
        self.assertNotIn("cmd", calls)

    def test_json_start_script_write_error_is_clean_json(self):
        os.makedirs(self.out)
        os.makedirs(os.path.join(self.out, "start.py"))
        rc, out, _, calls = self._run_json(self._json_argv())
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["output"])
        self.assertIn("could not write", summary["error"])
        self.assertIn("start.py", summary["error"])
        self.assertNotIn("cmd", calls)

    def test_json_loop_start_error_is_clean_json(self):
        rc, out, _, _ = self._run_json(
            self._json_argv(), side_effect=OSError("missing loop"),
        )
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["loop"])
        self.assertIn("could not start loop.py: missing loop", summary["error"])
        self.assertEqual(summary["start_script"], os.path.join(self.out, "start.py"))
        self.assertIsNone(summary["loop_returncode"])

    def test_json_invalid_args_and_validation_return_clean_json(self):
        cases = [
            (["--max-rounds", "0"], "--max-rounds"),
            (["--keep-rounds", "0"], "--keep-rounds"),
            (["--res", "-1"], "--res"),
            (["--samples", "0"], "--samples"),
            (["--timeout", "0"], "--timeout"),
            (["--target-size", "0"], "--target-size"),
            (["--target-size", "nan"], "--target-size"),
            (["--min-score", "11"], "--min-score"),
            (["--max-rounds", "abc"], "invalid int value"),
            (["--target-size", "abc"], "invalid float value"),
        ]
        for extra, expected in cases:
            with self.subTest(extra=extra):
                rc, out, _, calls = self._run_json(self._json_argv(*extra))
                self.assertEqual(rc, 1)
                summary = json.loads(out)
                self.assertEqual(summary["stage"], "from_text")
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["failed"], ["config"])
                self.assertIn(expected, summary["error"])
                self.assertNotIn("cmd", calls)
                self.assertNotIn("FAIL:", out)

    def test_non_json_invalid_int_arg_exits_with_code_two(self):
        argv = self._argv("a mug", "--llm-url", CFG["url"], "--llm-model", CFG["model"],
                          "--max-rounds", "abc")
        with mock.patch.object(from_text.sys, "argv", argv), \
                mock.patch.object(from_text, "generate_script",
                                  side_effect=AssertionError("must not call the model")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                from_text.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_json_loop_decode_and_subprocess_errors_are_clean(self):
        cases = [
            (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte"),
             "could not decode loop.py output"),
            (ValueError("embedded null byte"), "could not start loop.py"),
            (OSError("missing loop"), "could not start loop.py"),
        ]
        for exc, expected in cases:
            with self.subTest(exc=type(exc).__name__):
                rc, out, err, _ = self._run_json(self._json_argv(), side_effect=exc)
                self.assertEqual(rc, 1)
                summary = json.loads(out)
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["failed"], ["loop"])
                self.assertIn(expected, summary["error"])
                self.assertEqual(summary["start_script"], os.path.join(self.out, "start.py"))
                self.assertIsNone(summary["loop_returncode"])
                self.assertNotIn("FAIL:", out)
                self.assertIn("FAIL:", err)

    def test_json_non_utf8_loop_output_is_replaced_and_still_clean_json(self):
        rc, out, err, _ = self._run_json(
            self._json_argv(),
            run_stdout=b"loop bad \xff output\n",
            run_stderr=b"loop bad \xfe error\n",
        )
        self.assertEqual(rc, 0)
        summary = json.loads(out)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertIn("\ufffd", err)
        self.assertIn("loop bad", err)
        self.assertNotIn("loop bad", out)

    def test_no_key_flags_when_no_key_anywhere(self):
        with mock.patch.object(from_text.loop, "chat_completion", return_value=GOOD_REPLY), \
                mock.patch.object(from_text.subprocess, "run",
                                  return_value=mock.Mock(returncode=0)) as run_mock, \
                mock.patch.object(from_text.sys, "argv",
                                  self._argv("a mug", "--out", self.out,
                                             "--llm-url", CFG["url"],
                                             "--llm-model", CFG["model"],
                                             "--judge-model", "vision-model")), \
                redirect_stdout(io.StringIO()):
            rc = from_text.main()
        self.assertEqual(rc, 0)
        cmd = run_mock.call_args[0][0]
        self.assertNotIn("--llm-key", cmd)
        self.assertNotIn("--judge-key", cmd)
        self.assertEqual(cmd[cmd.index("--judge-url") + 1], CFG["url"])


if __name__ == "__main__":
    unittest.main()
