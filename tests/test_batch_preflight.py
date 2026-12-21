"""Tests for batch_preflight.py: globs, timeouts, broken JSON, exit codes.

Most tests mock subprocess.run, so they need no Blender. The last test is a real
Blender smoke test and is skipped when no Blender binary is installed.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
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


batch = _load("ai_batch_preflight_module", "batch_preflight.py")
run = _load("ai_batch_preflight_run", "run.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


def _summary(ok, failed=()):
    return json.dumps({
        "stage": "preflight", "ok": ok, "failed": list(failed),
        "checks": {}, "warnings": [], "layout": {},
    })


def _find_blender():
    env = os.environ.get("BLENDER_BIN", "")
    candidates = [
        env,
        "/Applications/Blender.app/Contents/MacOS/Blender",
        os.path.join(os.path.dirname(ROOT), "Blender.app", "Contents", "MacOS", "Blender"),
        shutil.which("blender") or "",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


BLENDER = _find_blender()


class FindScriptsTests(unittest.TestCase):
    def test_glob_expands_sorted_python_files_and_dedupes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.py", "b.py", "note.txt"):
                with open(os.path.join(tmp, name), "w", encoding="utf-8") as handle:
                    handle.write(SCRIPT)
            found = batch.find_scripts([
                os.path.join(tmp, "*.py"),
                os.path.join(tmp, "a.py"),
            ])
            self.assertEqual(sorted(os.path.basename(path) for path in found), ["a.py", "b.py"])
            self.assertEqual(len(found), 2)
            self.assertTrue(all(os.path.isabs(path) for path in found))

    def test_directory_match_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "dir.py"))
            with open(os.path.join(tmp, "real.py"), "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            found = batch.find_scripts([os.path.join(tmp, "*.py")])
            self.assertEqual([os.path.basename(path) for path in found], ["real.py"])

    def test_pattern_without_matches_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(batch.find_scripts([os.path.join(tmp, "missing_*.py")]), [])

    def test_empty_pattern_list_returns_empty(self):
        self.assertEqual(batch.find_scripts([]), [])
        self.assertEqual(batch.find_scripts(None), [])

    def test_relative_pattern_falls_back_to_script_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = os.path.join(tmp, "only_in_tmp_one.py")
            with open(example, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            with mock.patch.object(batch, "HERE", tmp):
                found = batch.find_scripts(["only_in_tmp_*.py"])
            self.assertEqual([os.path.basename(path) for path in found], ["only_in_tmp_one.py"])


class PreflightScriptTests(unittest.TestCase):
    def test_command_uses_diagnose_only_and_own_out_folder(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return mock.Mock(stdout=_summary(True), stderr="", returncode=0)

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(batch.subprocess, "run", side_effect=fake_run):
            out_dir = os.path.join(tmp, "out", "a")
            result = batch.preflight_script(os.path.join(tmp, "a.py"), out_dir,
                                            res=64, samples=2, timeout=90, blender="/bin/blender")
        self.assertTrue(result["ok"])
        self.assertEqual(result["script"], os.path.join(tmp, "a.py"))
        cmd, kwargs = calls[0]
        self.assertIn("--diagnose-only", cmd)
        self.assertEqual(cmd[cmd.index("--out") + 1], out_dir)
        self.assertEqual(cmd[cmd.index("--res") + 1], "64")
        self.assertEqual(cmd[cmd.index("--samples") + 1], "2")
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "90")
        self.assertEqual(cmd[cmd.index("--blender") + 1], "/bin/blender")
        self.assertEqual(cmd[1], batch.RUN)
        self.assertEqual(kwargs["timeout"], 120)

    def test_command_omits_blender_when_not_given(self):
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return mock.Mock(stdout=_summary(True), stderr="", returncode=0)

        with mock.patch.object(batch.subprocess, "run", side_effect=fake_run):
            batch.preflight_script("x.py", "/tmp/x")
        self.assertNotIn("--blender", captured["cmd"])

    def test_timeout_is_reported_as_failed_timeout(self):
        with mock.patch.object(batch.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired(cmd="run.py", timeout=330)):
            result = batch.preflight_script("x.py", "/tmp/x", timeout=300)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["timeout"])
        self.assertEqual(result["error"], "timeout")
        self.assertEqual(result["script"], "x.py")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["layout"], {})

    def test_broken_json_is_reported_as_no_json(self):
        with mock.patch.object(batch.subprocess, "run",
                               return_value=mock.Mock(stdout='{"ok": true, "failed": [', stderr="boom", returncode=1)):
            result = batch.preflight_script("x.py", "/tmp/x")
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["no_json"])
        self.assertIn("boom", result["error"])

    def test_empty_stdout_is_reported_as_no_json(self):
        with mock.patch.object(batch.subprocess, "run",
                               return_value=mock.Mock(stdout="", stderr="Blender crashed", returncode=1)):
            result = batch.preflight_script("x.py", "/tmp/x")
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["no_json"])
        self.assertIn("Blender crashed", result["error"])

    def test_non_object_json_is_reported_as_no_json(self):
        with mock.patch.object(batch.subprocess, "run",
                               return_value=mock.Mock(stdout='["not", "an", "object"]', stderr="", returncode=0)):
            result = batch.preflight_script("x.py", "/tmp/x")
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["no_json"])
        self.assertIn("not a JSON object", result["error"])

    def test_valid_json_keeps_original_fields_and_sets_script(self):
        payload = {"stage": "preflight", "ok": False, "failed": ["connected"],
                   "checks": {"connected": False}, "warnings": ["floating_part: Top"],
                   "layout": {"floating_parts": []}}
        with mock.patch.object(batch.subprocess, "run",
                               return_value=mock.Mock(stdout=json.dumps(payload), stderr="", returncode=1)):
            result = batch.preflight_script("x.py", "/tmp/x")
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["connected"])
        self.assertEqual(result["script"], "x.py")
        self.assertEqual(result["warnings"], ["floating_part: Top"])


class BatchTests(unittest.TestCase):
    def test_batch_all_ok_runs_each_script_in_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = [os.path.join(tmp, "a.py"), os.path.join(tmp, "b.py")]
            for script in scripts:
                with open(script, "w", encoding="utf-8") as handle:
                    handle.write(SCRIPT)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                return mock.Mock(stdout=_summary(True), stderr="", returncode=0)

            out_root = os.path.join(tmp, "out")
            with mock.patch.object(batch.subprocess, "run", side_effect=fake_run):
                summary = batch.batch(scripts, out_root)
        self.assertEqual(summary["stage"], "batch_preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["failed"], [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][calls[0].index("--out") + 1], os.path.join(out_root, "a"))
        self.assertEqual(calls[1][calls[1].index("--out") + 1], os.path.join(out_root, "b"))
        json.dumps(summary)

    def test_batch_lists_failed_script_with_failed_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = [os.path.join(tmp, "a.py"), os.path.join(tmp, "b.py")]
            outputs = [_summary(True), _summary(False, ["connected"])]
            with mock.patch.object(batch.subprocess, "run", side_effect=[
                mock.Mock(stdout=out, stderr="", returncode=0) for out in outputs
            ]):
                summary = batch.batch(scripts, os.path.join(tmp, "out"))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["failed"], [{"script": scripts[1], "failed": ["connected"]}])

    def test_batch_counts_timeout_and_no_json_as_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = [os.path.join(tmp, "a.py"), os.path.join(tmp, "b.py")]
            effects = [
                subprocess.TimeoutExpired(cmd="run.py", timeout=1),
                mock.Mock(stdout="garbage", stderr="", returncode=1),
            ]
            with mock.patch.object(batch.subprocess, "run", side_effect=effects):
                summary = batch.batch(scripts, os.path.join(tmp, "out"))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["passed"], 0)
        failed = {os.path.basename(item["script"]): item["failed"] for item in summary["failed"]}
        self.assertEqual(failed, {"a.py": ["timeout"], "b.py": ["no_json"]})

    def test_batch_with_empty_script_list_is_not_ok(self):
        summary = batch.batch([], "/tmp/out")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["passed"], 0)
        self.assertEqual(summary["failed"], [])


class MainTests(unittest.TestCase):
    def test_exit_zero_and_human_output_when_all_pass(self):
        ok_summary = {"ok": True, "count": 2, "passed": 2, "failed": [],
                      "scripts": [
                          {"script": "example_table.py", "ok": True, "warnings": []},
                          {"script": "example_chair.py", "ok": True, "warnings": []},
                      ]}
        with mock.patch.object(batch, "find_scripts", return_value=["example_table.py", "example_chair.py"]), \
             mock.patch.object(batch, "batch", return_value=ok_summary), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("example_table.py: OK", text)
        self.assertIn("example_chair.py: OK", text)
        self.assertIn("Batch pre-flight: 2/2 OK", text)

    def test_exit_one_and_warnings_when_a_script_fails(self):
        bad_summary = {"ok": False, "count": 2, "passed": 1,
                       "failed": [{"script": "x.py", "failed": ["connected"]}],
                       "scripts": [
                           {"script": "ok.py", "ok": True, "warnings": []},
                           {"script": "x.py", "ok": False, "failed": ["connected"],
                            "warnings": ["floating_part: Top.0", "w2", "w3", "w4"]},
                       ]}
        with mock.patch.object(batch, "find_scripts", return_value=["ok.py", "x.py"]), \
             mock.patch.object(batch, "batch", return_value=bad_summary), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 1)
        text = out.getvalue()
        self.assertIn("ok.py: OK", text)
        self.assertIn("x.py: FAIL (connected)", text)
        self.assertIn("warning: floating_part: Top.0", text)
        self.assertNotIn("w4", text)
        self.assertIn("Batch pre-flight: 1/2 OK", text)

    def test_failed_script_without_listed_checks_says_unknown(self):
        bad_summary = {"ok": False, "count": 1, "passed": 0,
                       "failed": [{"script": "x.py", "failed": ["timeout"]}],
                       "scripts": [{"script": "x.py", "ok": False, "failed": [], "warnings": []}]}
        with mock.patch.object(batch, "find_scripts", return_value=["x.py"]), \
             mock.patch.object(batch, "batch", return_value=bad_summary), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 1)
        self.assertIn("x.py: FAIL (unknown)", out.getvalue())

    def test_json_flag_prints_full_summary(self):
        payload = {"ok": True, "count": 1, "passed": 1, "failed": [],
                   "scripts": [{"script": "x.py", "ok": True}]}
        with mock.patch.object(batch, "find_scripts", return_value=["x.py"]), \
             mock.patch.object(batch, "batch", return_value=payload), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main(["--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), payload)

    def test_json_flag_with_failure_returns_one(self):
        payload = {"ok": False, "count": 1, "passed": 0,
                   "failed": [{"script": "x.py", "failed": ["upright"]}],
                   "scripts": [{"script": "x.py", "ok": False, "failed": ["upright"]}]}
        with mock.patch.object(batch, "find_scripts", return_value=["x.py"]), \
             mock.patch.object(batch, "batch", return_value=payload), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main(["--json"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out.getvalue())["failed"][0]["failed"], ["upright"])

    def test_no_matching_scripts_prints_json_error_and_returns_one(self):
        with mock.patch.object(batch, "find_scripts", return_value=[]), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main(["nothing_*.py"])
        self.assertEqual(code, 1)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["count"], 0)
        self.assertIn("no scripts found", payload["error"])
        self.assertIn("nothing_*.py", payload["error"])

    def test_options_are_passed_through_to_batch(self):
        captured = {}

        def fake_batch(scripts, out_root, **kwargs):
            captured["scripts"] = scripts
            captured["out_root"] = out_root
            captured["kwargs"] = kwargs
            return {"ok": True, "count": 1, "passed": 1, "failed": [],
                    "scripts": [{"script": scripts[0], "ok": True}]}

        with mock.patch.object(batch, "find_scripts", return_value=["a.py"]), \
             mock.patch.object(batch, "batch", side_effect=fake_batch), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            code = batch.main(["a.py", "--out", "/tmp/o", "--res", "64", "--samples", "2",
                               "--timeout", "45", "--blender", "/bin/blender"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["scripts"], ["a.py"])
        self.assertEqual(captured["out_root"], "/tmp/o")
        self.assertEqual(captured["kwargs"], {"res": 64, "samples": 2, "timeout": 45,
                                              "blender": "/bin/blender"})

    def test_empty_blender_flag_becomes_none(self):
        captured = {}

        def fake_batch(scripts, out_root, **kwargs):
            captured["kwargs"] = kwargs
            return {"ok": True, "count": 1, "passed": 1, "failed": [],
                    "scripts": [{"script": scripts[0], "ok": True}]}

        with mock.patch.object(batch, "find_scripts", return_value=["a.py"]), \
             mock.patch.object(batch, "batch", side_effect=fake_batch), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            batch.main(["a.py"])
        self.assertIsNone(captured["kwargs"]["blender"])

    def test_default_pattern_uses_example_glob(self):
        captured = {}

        def fake_find(patterns):
            captured["patterns"] = patterns
            return []

        with mock.patch.object(batch, "find_scripts", side_effect=fake_find), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            code = batch.main([])
        self.assertEqual(code, 1)
        self.assertEqual(captured["patterns"], [os.path.join(batch.HERE, "example_*.py")])


class FindBlenderTests(unittest.TestCase):
    def test_find_blender_falls_back_to_applications(self):
        app_path = "/Applications/Blender.app/Contents/MacOS/Blender"

        def fake_exists(path):
            return path == app_path

        with mock.patch.dict(os.environ, {"BLENDER_BIN": ""}, clear=False), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("os.path.exists", side_effect=fake_exists):
            found = run.find_blender("")
        self.assertEqual(found, app_path)

    def test_find_blender_prefers_explicit_path(self):
        with mock.patch("os.path.exists", side_effect=lambda path: path == "/custom/blender"):
            self.assertEqual(run.find_blender("/custom/blender"), "/custom/blender")

    def test_find_blender_raises_when_nothing_found(self):
        with mock.patch.dict(os.environ, {"BLENDER_BIN": ""}, clear=False), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("os.path.exists", return_value=False):
            with self.assertRaises(SystemExit):
                run.find_blender("")


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderSmokeTest(unittest.TestCase):
    """Real Blender run through batch_preflight.py on the example table script."""

    def test_batch_preflight_on_example_table_with_real_blender(self):
        script = os.path.join(ROOT, "example_table.py")
        self.assertTrue(os.path.exists(script))
        with tempfile.TemporaryDirectory() as tmp:
            argvs = [
                ["batch_preflight.py", script, "--out", tmp, "--res", "64", "--samples", "2",
                 "--timeout", "180", "--json"],
                ["batch_preflight.py", script, "--out", tmp, "--res", "64", "--samples", "2",
                 "--timeout", "180"],
            ]
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                code = batch.main(argvs[0][1:])
            self.assertEqual(code, 0, out.getvalue())
            payload = json.loads(out.getvalue())
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out2:
                code2 = batch.main(argvs[1][1:])
            self.assertEqual(code2, 0, out2.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["passed"], 1)
        item = payload["scripts"][0]
        self.assertEqual(item["stage"], "preflight")
        self.assertTrue(item["ok"])
        self.assertEqual(item["failed"], [])
        self.assertEqual(item["script"], os.path.abspath(script))
        self.assertTrue(all(item["checks"].values()))
        self.assertEqual(item["layout"]["overlap_pairs"], 0)
        self.assertEqual(item["layout"]["floating_parts"], [])
        self.assertIn("example_table.py: OK", out2.getvalue())


if __name__ == "__main__":
    unittest.main()
