"""Unit tests for the helpers in autopr.py (no git, gh or network needed)."""

import json
import os
import sys
import types
import unittest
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


class PrNumberTests(unittest.TestCase):
    def test_reads_number_from_url(self):
        self.assertEqual(autopr.pr_number_from_url("https://github.com/o/r/pull/42"), 42)

    def test_returns_none_without_pr(self):
        self.assertIsNone(autopr.pr_number_from_url("https://github.com/o/r"))
        self.assertIsNone(autopr.pr_number_from_url(""))


def _proc(stdout):
    return types.SimpleNamespace(stdout=stdout)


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


if __name__ == "__main__":
    unittest.main()
