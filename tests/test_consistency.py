"""Consistency checks: README flags match --help, examples stay clean."""

import ast
import glob
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FLAG_RE = re.compile(r"--[a-z][a-z0-9-]*")
EXTERNAL_FLAGS = {"--alias", "--delete-branch", "--host", "--port", "--python-exit-code", "--squash"}
CLI_SCRIPTS = ["run.py", "loop.py", "from_text.py", "batch_preflight.py", "autopr.py", "judge.py"]


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
        return handle.read()


class HelpFlagConsistencyTests(unittest.TestCase):
    def test_readme_flags_match_help_flags(self):
        readme_flags = set(FLAG_RE.findall(_read("README.md")))
        helped_flags = set()
        for name in CLI_SCRIPTS:
            proc = subprocess.run(
                [sys.executable, os.path.join(ROOT, name), "--help"],
                capture_output=True, text=True, errors="replace", timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"{name} --help failed: {proc.stderr}")
            flags = set(FLAG_RE.findall(proc.stdout + proc.stderr)) - {"--help"}
            self.assertTrue(flags, f"{name} --help lists no flags")
            helped_flags |= flags
        documented = readme_flags - EXTERNAL_FLAGS
        missing_in_help = sorted(documented - helped_flags)
        missing_in_readme = sorted(helped_flags - readme_flags)
        self.assertEqual(missing_in_help, [], "README documents flags that --help does not list")
        self.assertEqual(missing_in_readme, [], "--help lists flags that the README does not document")

    def test_all_cli_scripts_support_json_flag(self):
        for name in CLI_SCRIPTS:
            with self.subTest(script=name):
                proc = subprocess.run(
                    [sys.executable, os.path.join(ROOT, name), "--help"],
                    capture_output=True, text=True, errors="replace", timeout=30,
                )
                self.assertEqual(proc.returncode, 0, f"{name} --help failed: {proc.stderr}")
                self.assertIn("--json", proc.stdout + proc.stderr)

    def test_judge_docs_mention_strict_report_json_mode(self):
        readme = _read("README.md")
        self.assertIn("judge.py", readme)
        self.assertIn("--report", readme)
        self.assertIn("not valid UTF-8", readme)
        self.assertIn("missing render files", readme)

    def test_docs_mention_hardening_for_run_batch_harness_and_autopr(self):
        readme = _read("README.md")
        for phrase in (
            "rejects non-finite numbers",
            "invalid numeric args",
            "clean `--json` errors",
            "Invalid glob patterns",
            "non-finite vertex coordinates",
            "embedded null bytes",
            "decode loop.py output",
            "layout_warnings()",
            "strict JSON",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, readme)

    def test_cli_scripts_share_cli_util_json_helpers(self):
        readme = _read("README.md")
        for phrase in (
            "cli_util.py",
            "_as_text",
            "_reject_constant",
            "_has_nonfinite",
            "_json_safe",
            "read_utf8_json",
            "write_utf8_json",
            "LoopDiagnoseOnlyJsonTests",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, readme)
        duplicate_helpers = (
            "def _reject_constant",
            "def _has_nonfinite",
            "def _json_safe",
            "def _as_text",
            "def _print_json",
            "def _print_json_summary",
        )
        for name in CLI_SCRIPTS:
            text = _read(name)
            with self.subTest(script=name):
                self.assertIn("cli_util", text)
                for helper in duplicate_helpers:
                    self.assertNotIn(helper, text)
        for name in ("geometry_diag.py", "repair_prompts.py", "blender_harness.py"):
            with self.subTest(script=name):
                self.assertNotIn("def _json_safe", _read(name))
        self.assertNotIn("def _finite", _read("repair_prompts.py"))
        harness_text = _read("blender_harness.py")
        self.assertNotIn("def _finite_or_none", harness_text)
        self.assertNotIn("def _finite_number", harness_text)
        self.assertIn("cli_util.write_utf8_json", harness_text)
        self.assertIn("characters omitted", readme)
        self.assertIn("non-PNG render files", readme)

    def test_external_flags_are_real_readme_examples(self):
        readme = _read("README.md")
        for flag in sorted(EXTERNAL_FLAGS):
            self.assertIn(flag, readme)


class ExampleConsistencyTests(unittest.TestCase):
    def test_examples_compile_and_stay_clean(self):
        paths = sorted(glob.glob(os.path.join(ROOT, "example_*.py")))
        self.assertEqual(len(paths), 6, "expected six example_*.py scripts")
        readme = _read("README.md")
        for path in paths:
            name = os.path.basename(path)
            with self.subTest(example=name):
                text = _read(name)
                compile(text, path, "exec")
                tree = ast.parse(text, filename=path)
                self.assertTrue(ast.get_docstring(tree), f"{name} has no docstring")
                self.assertIn("import bpy", text)
                self.assertIn("read_factory_settings(use_empty=True)", text)
                self.assertNotIn("\t", text)
                self.assertTrue(text.endswith("\n"), f"{name} has no final newline")
                markers = "|".join(("TO" + "DO", "FIX" + "ME", "XX" + "X"))
                self.assertNotRegex(text, r"(?i)\b(" + markers + r")\b")
                self.assertNotRegex(text, r"except\s*:")
                self.assertIn(name, readme, f"{name} is not listed in README.md")

    def test_readme_mentions_only_existing_examples(self):
        on_disk = {os.path.basename(path) for path in glob.glob(os.path.join(ROOT, "example_*.py"))}
        mentioned = set(re.findall(r"example_[a-z0-9_]+\.py", _read("README.md")))
        self.assertEqual(mentioned, on_disk)


if __name__ == "__main__":
    unittest.main()
