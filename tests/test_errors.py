"""Error-branch tests: non-UTF-8 process output, HTTP failures in loop.py,
broken render paths in judge.py, and autopr.py error exits."""

import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


autopr = _load("ai_errors_autopr", "autopr.py")
loop = _load("ai_errors_loop", "loop.py")
judge = _load("ai_errors_judge", "judge.py")
run = _load("ai_errors_run", "run.py")
batch = _load("ai_errors_batch", "batch_preflight.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


def _write_executable(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class AutoprRunTests(unittest.TestCase):
    def test_run_reads_non_utf8_output(self):
        code = "import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe done\\n')"
        proc = autopr.run([sys.executable, "-c", code], cwd=ROOT)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("ok ", proc.stdout)
        self.assertIn("done", proc.stdout)
        self.assertIn("\ufffd", proc.stdout)

    def test_failed_command_raises_with_code_and_non_utf8_tail(self):
        code = "import sys; sys.stdout.buffer.write(b'bad \\xff tail'); sys.exit(3)"
        with self.assertRaises(RuntimeError) as ctx:
            autopr.run([sys.executable, "-c", code], cwd=ROOT)
        message = str(ctx.exception)
        self.assertIn("command failed (3)", message)
        self.assertIn("tail", message)

    def test_check_false_returns_failing_process(self):
        code = "import sys; sys.exit(2)"
        proc = autopr.run([sys.executable, "-c", code], cwd=ROOT, check=False)
        self.assertEqual(proc.returncode, 2)

    def test_poll_checks_skips_non_json_output(self):
        replies = [
            types.SimpleNamespace(stdout="not json at all"),
            types.SimpleNamespace(stdout=json.dumps([{"name": "tests", "state": "SUCCESS", "bucket": "pass"}])),
        ]
        with mock.patch.object(autopr, "gh", side_effect=lambda *a, **k: replies.pop(0)), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=100)
        self.assertTrue(ok)
        self.assertEqual(len(checks), 1)
        self.assertIn("passed", message)


class AutoprMainErrorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _main(self, argv, fake_run):
        with mock.patch.object(autopr, "run", side_effect=fake_run), \
                mock.patch.object(autopr.sys, "argv", ["autopr.py", *argv]), \
                redirect_stdout(io.StringIO()) as out:
            rc = autopr.main()
        return rc, out.getvalue()

    def test_non_github_remote_fails_at_checks(self):
        def fake_run(cmd, cwd, check=True):
            if cmd[:2] == ["git", "rev-parse"]:
                return types.SimpleNamespace(returncode=0, stdout="true\n", stderr="")
            if cmd[:2] == ["git", "remote"]:
                return types.SimpleNamespace(returncode=0, stdout="git@gitlab.com:x/y.git\n", stderr="")
            raise AssertionError(cmd)

        rc, out = self._main(["--repo", self.tmp.name, "--title", "T", "--json"], fake_run)
        self.assertEqual(rc, 1)
        self.assertIn("origin is not a GitHub remote", out)
        self.assertIn('"step": "checks"', out)

    def test_no_changes_fails_at_checks(self):
        def fake_run(cmd, cwd, check=True):
            if cmd[:2] == ["git", "rev-parse"]:
                return types.SimpleNamespace(returncode=0, stdout="true\n", stderr="")
            if cmd[:2] == ["git", "remote"]:
                return types.SimpleNamespace(returncode=0, stdout="https://github.com/o/r.git\n", stderr="")
            if cmd[:2] == ["gh", "auth"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["git", "status"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(cmd)

        rc, out = self._main(["--repo", self.tmp.name, "--title", "T", "--json"], fake_run)
        self.assertEqual(rc, 1)
        self.assertIn("no changes in the working tree", out)

    def test_missing_patch_file_fails_at_checks(self):
        def fake_run(cmd, cwd, check=True):
            if cmd[:2] == ["git", "rev-parse"]:
                return types.SimpleNamespace(returncode=0, stdout="true\n", stderr="")
            if cmd[:2] == ["git", "remote"]:
                return types.SimpleNamespace(returncode=0, stdout="https://github.com/o/r.git\n", stderr="")
            if cmd[:2] == ["gh", "auth"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(cmd)

        rc, out = self._main(
            ["--repo", self.tmp.name, "--title", "T", "--patch", os.path.join(self.tmp.name, "missing.patch"), "--json"],
            fake_run,
        )
        self.assertEqual(rc, 1)
        self.assertIn("patch file not found", out)

    def test_existing_branch_fails_at_branch_step(self):
        def fake_run(cmd, cwd, check=True):
            if cmd[:2] == ["git", "rev-parse"]:
                return types.SimpleNamespace(returncode=0, stdout="true\n", stderr="")
            if cmd[:2] == ["git", "remote"]:
                return types.SimpleNamespace(returncode=0, stdout="https://github.com/o/r.git\n", stderr="")
            if cmd[:2] == ["gh", "auth"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["git", "status"]:
                return types.SimpleNamespace(returncode=0, stdout=" M file\n", stderr="")
            if cmd[:2] == ["git", "fetch"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["git", "rev-parse"] and "--verify" in cmd:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(cmd)

        rc, out = self._main(
            ["--repo", self.tmp.name, "--title", "T", "--branch", "taken", "--skip-local-test", "--json"],
            fake_run,
        )
        self.assertEqual(rc, 1)
        self.assertIn("branch already exists: taken", out)


class LoopRoundNonUtf8Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.args = types.SimpleNamespace(res=64, samples=2, timeout=20)

    def test_run_round_survives_non_utf8_blender_output(self):
        fake = os.path.join(self.tmp.name, "fake_blender.py")
        _write_executable(
            fake,
            "import sys\n"
            "sys.stdout.buffer.write(b'bad \\xff\\xfe output\\n')\n"
            "sys.stdout.flush()\n"
            "sys.exit(1)\n",
        )
        round_dir = os.path.join(self.tmp.name, "round_1")
        with mock.patch.object(loop, "RUN", fake):
            report = loop.run_round(os.path.join(self.tmp.name, "build.py"), round_dir, self.args)
        self.assertFalse(report["ok"])
        self.assertIn("Blender run failed without a report", report["error"])
        self.assertIn("output", report["error"])
        self.assertIn("\ufffd", report["error"])

    def test_run_round_ignores_non_utf8_report_file(self):
        round_dir = os.path.join(self.tmp.name, "round_2")
        os.makedirs(round_dir)
        with open(os.path.join(round_dir, "report.json"), "wb") as handle:
            handle.write(b"\xff\xfe not json")
        fake_proc = types.SimpleNamespace(returncode=1, stdout="", stderr="no report")
        with mock.patch.object(loop.subprocess, "run", return_value=fake_proc):
            report = loop.run_round(os.path.join(self.tmp.name, "build.py"), round_dir, self.args)
        self.assertFalse(report["ok"])
        self.assertIn("Blender run failed without a report", report["error"])
        self.assertIn("no report", report["error"])


class _LlmHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.server.count += 1
        queue = self.server.queue
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ChatCompletionHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _LlmHandler)
        cls.server.count = 0
        cls.server.queue = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.cfg = {"url": cls.url, "model": "test-model", "key": ""}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        self.server.count = 0
        self.server.queue = []

    def _call(self):
        with mock.patch.object(loop.time, "sleep"):
            return loop.chat_completion(self.cfg, "sys", "user")

    def test_client_error_is_not_retried(self):
        self.server.queue = [(400, '{"error": "bad request"}')]
        with self.assertRaises(RuntimeError) as ctx:
            self._call()
        self.assertEqual(self.server.count, 1)
        self.assertIn("LLM endpoint failed", str(ctx.exception))

    def test_server_error_is_retried_three_times(self):
        self.server.queue = [(500, '{"error": "boom"}')]
        with self.assertRaises(RuntimeError) as ctx:
            self._call()
        self.assertEqual(self.server.count, 3)
        self.assertIn("LLM endpoint failed", str(ctx.exception))

    def test_server_error_then_success(self):
        self.server.queue = [
            (500, '{"error": "temporary"}'),
            (200, json.dumps({"choices": [{"message": {"content": "hello"}}]})),
        ]
        self.assertEqual(self._call(), "hello")
        self.assertEqual(self.server.count, 2)

    def test_rate_limit_then_success(self):
        self.server.queue = [
            (429, '{"error": "slow down"}'),
            (200, json.dumps({"choices": [{"message": {"content": "ok"}}]})),
        ]
        self.assertEqual(self._call(), "ok")
        self.assertEqual(self.server.count, 2)

    def test_invalid_json_body_raises_runtime_error(self):
        self.server.queue = [(200, "this is not json")]
        with self.assertRaises(RuntimeError) as ctx:
            self._call()
        self.assertEqual(self.server.count, 1)
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_null_content_raises_runtime_error(self):
        self.server.queue = [(200, json.dumps({"choices": [{"message": {"content": None}}]}))]
        with self.assertRaises(RuntimeError) as ctx:
            self._call()
        self.assertIn("could not read the LLM reply", str(ctx.exception))

    def test_empty_choices_raises_runtime_error(self):
        self.server.queue = [(200, json.dumps({"choices": []}))]
        with self.assertRaises(RuntimeError) as ctx:
            self._call()
        self.assertIn("could not read the LLM reply", str(ctx.exception))

    def test_connection_error_is_retried_then_raises(self):
        with mock.patch.object(loop.urllib.request, "urlopen",
                               side_effect=urllib.error.URLError("refused")), \
                mock.patch.object(loop.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                loop.chat_completion(self.cfg, "sys", "user")
        self.assertIn("refused", str(ctx.exception))


class JudgeRenderEdgeTests(unittest.TestCase):
    def test_empty_render_list_returns_error(self):
        verdict = judge.judge_renders("a mug", [], "http://x", "vision")
        self.assertEqual(verdict, {"error": "no renders to judge"})

    def test_missing_render_file_returns_error_instead_of_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "front.png")
            verdict = judge.judge_renders("a mug", [missing], "http://x", "vision")
        self.assertIn("error", verdict)
        self.assertIn("could not read render", verdict["error"])

    def _call_with_render(self, fake_urlopen):
        with tempfile.TemporaryDirectory() as tmp:
            render = os.path.join(tmp, "front.png")
            with open(render, "wb") as handle:
                handle.write(b"png")
            with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen):
                return judge.judge_renders("a mug", [render], "http://x/v1", "vision")

    def test_http_error_returns_error_dict(self):
        def fake_urlopen(request, timeout=0):
            raise urllib.error.HTTPError("http://x/v1/chat/completions", 500, "Server Error", {}, None)

        verdict = self._call_with_render(fake_urlopen)
        self.assertIn("judge endpoint failed", verdict["error"])

    def test_non_json_http_body_returns_error_dict(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return b"not json"

        verdict = self._call_with_render(lambda request, timeout=0: _Resp())
        self.assertIn("could not read judge reply", verdict["error"])

    def test_non_text_judge_reply_returns_error(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                return json.dumps({"choices": [{"message": {"content": 42}}]}).encode("utf-8")

        verdict = self._call_with_render(lambda request, timeout=0: _Resp())
        self.assertEqual(verdict, {"error": "judge reply has no text"})


class SubprocessNonUtf8Tests(unittest.TestCase):
    def test_run_main_survives_non_utf8_blender_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            fake_blender = os.path.join(tmp, "fake_blender.sh")
            _write_executable(fake_blender, "#!/bin/sh\nprintf 'bad \\377\\376 output'\n")
            argv = ["run.py", script, "--out", os.path.join(tmp, "out")]
            with mock.patch.object(run, "find_blender", return_value=fake_blender), \
                    mock.patch.object(run.sys, "argv", argv), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                code = run.main()
            self.assertEqual(code, 1)
            self.assertIn("no report from Blender", out.getvalue())
            self.assertIn("\ufffd", err.getvalue())

    def test_batch_preflight_survives_non_utf8_child_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            fake_runner = os.path.join(tmp, "fake_runner.py")
            _write_executable(
                fake_runner,
                "import sys\n"
                "sys.stdout.buffer.write(b'bad \\xff\\xfe output\\n')\n"
                "sys.stdout.flush()\n",
            )
            with mock.patch.object(batch, "RUN", fake_runner):
                summary = batch.preflight_script(script, os.path.join(tmp, "out"), python=sys.executable, timeout=20)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["no_json"])
        self.assertIn("output", summary["error"])


if __name__ == "__main__":
    unittest.main()
