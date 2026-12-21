"""Unit tests for the helpers in autopr.py (no git, gh or network needed)."""

import io
import json
import os
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import autopr  # noqa: E402


class SlugTests(unittest.TestCase):
    def test_slug_from_title(self):
        self.assertEqual(autopr.slugify("Add rule fixer test"), "add-rule-fixer-test")

    def test_slug_strips_and_limits(self):
        self.assertEqual(autopr.slugify("  !!!  "), "change")
        self.assertLessEqual(len(autopr.slugify("a" * 80)), 40)
        self.assertEqual(autopr.slugify(None), "change")
        self.assertEqual(autopr.slugify(123), "123")


class PrNumberTests(unittest.TestCase):
    def test_reads_number_from_url(self):
        self.assertEqual(autopr.pr_number_from_url("https://github.com/o/r/pull/42"), 42)

    def test_returns_none_without_pr(self):
        self.assertIsNone(autopr.pr_number_from_url("https://github.com/o/r"))
        self.assertIsNone(autopr.pr_number_from_url(""))
        self.assertIsNone(autopr.pr_number_from_url(None))
        self.assertIsNone(autopr.pr_number_from_url(123))


def _proc(stdout):
    return types.SimpleNamespace(stdout=stdout)


def _cmd(returncode=0, stdout="", stderr=""):
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class RunErrorTests(unittest.TestCase):
    def test_missing_command_raises_runtime_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            autopr.run(["/nonexistent/autopr_command_xyz"], cwd=ROOT)
        self.assertIn("could not start command", str(ctx.exception))

    def test_embedded_null_command_raises_runtime_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            autopr.run(["git", "\x00"], cwd=ROOT)
        self.assertIn("could not start command", str(ctx.exception))


class PollChecksTests(unittest.TestCase):
    def test_waits_until_pass(self):
        replies = [
            _proc(json.dumps([{"name": "tests", "state": "in_progress", "bucket": "pending"}])),
            _proc(json.dumps([{"name": "tests", "state": "success", "bucket": "pass"}])),
        ]
        with mock.patch.object(autopr, "gh", side_effect=lambda *a, **k: replies.pop(0)), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=10)
        self.assertTrue(ok)
        self.assertEqual(len(checks), 1)
        self.assertIn("passed", message)

    def test_failed_check_is_reported(self):
        reply = json.dumps([{"name": "tests", "state": "failure", "bucket": "fail"}])
        with mock.patch.object(autopr, "gh", return_value=_proc(reply)):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=10)
        self.assertFalse(ok)
        self.assertIn("tests=failure", message)

    def test_no_checks_times_out_after_wait(self):
        with mock.patch.object(autopr, "gh", return_value=_proc("")), \
                mock.patch.object(autopr.time, "time", side_effect=[0, 0, 100]), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=9000, poll=0, no_checks_wait=45)
        self.assertFalse(ok)
        self.assertEqual(checks, [])
        self.assertIn("no CI checks appeared", message)

    def test_checks_running_too_long_timeout(self):
        reply = json.dumps([{"name": "tests", "state": "in_progress", "bucket": "pending"}])
        with mock.patch.object(autopr, "gh", return_value=_proc(reply)), \
                mock.patch.object(autopr.time, "time", side_effect=[0, 0, 100]), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=45)
        self.assertFalse(ok)
        self.assertIn("timeout", message)

    def test_non_list_json_reply_is_ignored_until_pass(self):
        replies = [
            _proc(json.dumps({"message": "rate limited"})),
            _proc(json.dumps([{"name": "tests", "state": "success", "bucket": "pass"}, "junk"])),
        ]
        with mock.patch.object(autopr, "gh", side_effect=lambda *a, **k: replies.pop(0)), \
                mock.patch.object(autopr.time, "time", side_effect=[0, 0]), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=10)
        self.assertTrue(ok)
        self.assertEqual(len(checks), 1)
        self.assertIn("passed", message)

    def test_failed_check_without_name_does_not_crash(self):
        reply = json.dumps([{"state": "failure", "bucket": "fail"}])
        with mock.patch.object(autopr, "gh", return_value=_proc(reply)):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=10)
        self.assertFalse(ok)
        self.assertIn("check=failure", message)

    def test_missing_or_null_bucket_waits_as_pending(self):
        replies = [
            _proc(json.dumps([{"name": "tests", "state": "queued"}])),
            _proc(json.dumps([{"name": "tests", "state": "queued", "bucket": None}])),
            _proc(json.dumps([{"name": "tests", "state": "success", "bucket": "pass"}])),
        ]
        with mock.patch.object(autopr, "gh", side_effect=lambda *a, **k: replies.pop(0)), \
                mock.patch.object(autopr.time, "time", side_effect=[0, 0, 0, 0]), \
                mock.patch.object(autopr.time, "sleep"):
            ok, checks, message = autopr.poll_checks(1, timeout=60, poll=0, no_checks_wait=10)
        self.assertTrue(ok)
        self.assertEqual(len(checks), 1)


class MainErrorPathTests(unittest.TestCase):
    def _main(self, argv, fake_run, local_proc=None):
        patches = [
            mock.patch.object(autopr, "run", side_effect=fake_run),
            mock.patch.object(autopr.sys, "argv", ["autopr.py", *argv]),
        ]
        if local_proc is not None:
            patches.append(mock.patch.object(autopr.subprocess, "run", return_value=local_proc))
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            for patcher in patches:
                patcher.start()
            try:
                rc = autopr.main()
            finally:
                for patcher in reversed(patches):
                    patcher.stop()
        return rc, out.getvalue(), err.getvalue()

    def _full_fake(self, calls, pr_url="https://github.com/o/r/pull/55"):
        def fake_run(cmd, cwd, check=True):
            calls.append(cmd)
            if cmd[:2] == ["git", "rev-parse"] and "--verify" in cmd:
                return _cmd(1)
            if cmd[:2] == ["git", "rev-parse"]:
                return _cmd(0, "true\n")
            if cmd[:2] == ["git", "remote"]:
                return _cmd(0, "https://github.com/o/r.git\n")
            if cmd[:2] == ["gh", "auth"]:
                return _cmd(0)
            if cmd[:2] == ["git", "status"]:
                return _cmd(0, " M file\n")
            if cmd[:2] in (["git", "fetch"], ["git", "checkout"], ["git", "branch"],
                           ["git", "add"], ["git", "commit"], ["git", "push"]):
                return _cmd(0)
            if cmd[:2] == ["gh", "pr"] and cmd[2] == "create":
                return _cmd(0, pr_url + "\n")
            if cmd[:2] == ["gh", "pr"] and cmd[2] in ("merge", "comment", "close", "checks"):
                return _cmd(0, "[]" if cmd[2] == "checks" else "")
            raise AssertionError(cmd)
        return fake_run

    def test_non_github_remote_json_output_is_pure_json(self):
        def fake_run(cmd, cwd, check=True):
            if cmd[:2] == ["git", "rev-parse"]:
                return _cmd(0, "true\n")
            if cmd[:2] == ["git", "remote"]:
                return _cmd(0, "git@gitlab.com:x/y.git\n")
            raise AssertionError(cmd)

        rc, out, err = self._main(["--repo", ROOT, "--title", "T", "--json"], fake_run)
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["step"], "checks")
        self.assertFalse(summary["ok"])
        self.assertIn("origin is not a GitHub remote", summary["message"])
        self.assertIn("FAIL:", err)
        self.assertNotIn("FAIL:", out)

    def test_invalid_cli_values_exit_before_any_command(self):
        cases = [
            ["--title", "T", "--timeout", "0"],
            ["--title", "T", "--poll", "-1"],
            ["--title", "T", "--no-checks-wait", "-1"],
            ["--title", "   "],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with mock.patch.object(autopr, "run", side_effect=AssertionError("must not run")), \
                        mock.patch.object(autopr.sys, "argv", ["autopr.py", "--repo", ROOT, *argv]), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        autopr.main()
                self.assertEqual(ctx.exception.code, 2)

    def test_local_test_failure_discards_branch_and_prints_clean_json(self):
        calls = []
        fake_run = self._full_fake(calls)
        local_proc = _cmd(2, "1 failed\n", "traceback")
        rc, out, err = self._main(
            ["--repo", ROOT, "--title", "T", "--json"], fake_run, local_proc,
        )
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["step"], "local test")
        self.assertFalse(summary["ok"])
        self.assertIn("local tests failed", summary["message"])
        self.assertIn("1 failed", summary["message"])
        flattened = [" ".join(cmd) for cmd in calls]
        self.assertTrue(any("git checkout origin/main" in line for line in flattened))
        self.assertTrue(any("git branch -D" in line for line in flattened))
        self.assertFalse(any("git push" in line for line in flattened))
        self.assertFalse(any("gh pr create" in line for line in flattened))
        self.assertIn("FAIL:", err)
        self.assertNotIn("FAIL:", out)

    def test_poll_checks_error_is_reported_cleanly(self):
        calls = []
        fake_run = self._full_fake(calls)
        with mock.patch.object(autopr, "poll_checks", side_effect=RuntimeError("gh crashed")):
            rc, out, err = self._main(
                ["--repo", ROOT, "--title", "T", "--skip-local-test", "--json"], fake_run,
            )
        self.assertEqual(rc, 1)
        summary = json.loads(out)
        self.assertEqual(summary["step"], "ci")
        self.assertEqual(summary["pr_number"], 55)
        self.assertFalse(summary["merged"])
        self.assertIn("could not read CI checks: gh crashed", summary["message"])
        self.assertFalse(any(cmd[:2] == ["gh", "pr"] and cmd[2] == "merge" for cmd in calls))
        self.assertNotIn("FAIL:", out)

    def test_invalid_cli_with_json_returns_clean_json_error(self):
        cases = [
            ["--title", "T", "--timeout", "0", "--json"],
            ["--title", "T", "--poll", "-1", "--json"],
            ["--title", "   ", "--json"],
            ["--title", "T", "--test", "   ", "--json"],
            ["--title", "T", "--base", "  ", "--json"],
            ["--title", "T", "--repo", "  ", "--json"],
            ["--title", "T", "--timeout", "abc", "--json"],
            ["--json"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                rc, out, err = self._main(argv, lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
                self.assertEqual(rc, 1)
                summary = json.loads(out)
                self.assertEqual(summary["step"], "init")
                self.assertFalse(summary["ok"])
                self.assertTrue(summary["message"])
                self.assertIn("FAIL:", err)
                self.assertNotIn("FAIL:", out)

    def test_local_test_start_oserror_discards_branch_clean_json(self):
        calls = []
        fake_run = self._full_fake(calls)
        with mock.patch.object(autopr, "run", side_effect=fake_run), \
                mock.patch.object(autopr.sys, "argv", ["autopr.py", "--repo", ROOT, "--title", "T", "--json"]), \
                mock.patch.object(autopr.subprocess, "run", side_effect=OSError("no shell")), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            rc = autopr.main()
        self.assertEqual(rc, 1)
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["step"], "local test")
        self.assertIn("could not run the test command", summary["message"])
        flattened = [" ".join(cmd) for cmd in calls]
        self.assertTrue(any("git checkout origin/main" in line for line in flattened))
        self.assertTrue(any("git branch -D" in line for line in flattened))
        self.assertFalse(any("git push" in line for line in flattened))
        self.assertIn("FAIL:", err.getvalue())
        self.assertNotIn("FAIL:", out.getvalue())

    def test_dry_run_prints_clean_json_and_discards_branch(self):
        calls = []
        rc, out, err = self._main(
            ["--repo", ROOT, "--title", "T", "--dry-run", "--skip-local-test", "--json"],
            self._full_fake(calls),
        )
        self.assertEqual(rc, 0)
        summary = json.loads(out)
        self.assertEqual(summary["step"], "dry-run")
        self.assertTrue(summary["ok"])
        self.assertFalse(summary["merged"])
        flattened = [" ".join(cmd) for cmd in calls]
        self.assertTrue(any("git checkout origin/main" in line for line in flattened))
        self.assertTrue(any("git branch -D" in line for line in flattened))
        self.assertFalse(any("git push" in line for line in flattened))
        self.assertIn("OK:", err)
        self.assertNotIn("OK:", out)


if __name__ == "__main__":
    unittest.main()
