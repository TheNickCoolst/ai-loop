"""Demo test: passes on macOS, fails on the Linux CI runner (shows the red CI path)."""

import sys
import unittest


class PlatformDemoTest(unittest.TestCase):
    def test_runs_on_macos_only(self):
        self.assertEqual(sys.platform, "darwin")
