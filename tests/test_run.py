"""Tests for run.py: Blender lookup, report parsing, summary, exit codes and errors.

Most tests mock subprocess.run, so they need no Blender. The last class runs
real Blender: loop.py --fixer rules must repair an open, floating plane script
into a clean final.py that passes run.py.
"""

import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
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


run = _load("ai_run_test_run", "run.py")
loop = _load("ai_run_test_loop", "loop.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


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

FAKE_HANGING_BLENDER = """#!/usr/bin/env python3
import os
import subprocess
import sys
import time

out_dir = sys.argv[sys.argv.index("--") + 2]
renders = os.path.join(out_dir, "renders")
os.makedirs(renders, exist_ok=True)
with open(os.path.join(renders, "front.png"), "wb") as handle:
    handle.write(b"\\x89PNG\\r\\n\\x1a\\npartial")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
with open(os.path.join(out_dir, "child.pid"), "w", encoding="utf-8") as handle:
    handle.write(str(child.pid))
sys.stdout.write("rendering front view...\\n")
sys.stdout.flush()
time.sleep(30)
"""


def _write_executable(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, 0o755)


FLOATING_OPEN_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()
bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.3)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 1.3), verts=bm.verts[:])
mesh = bpy.data.meshes.new("Plane")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Plane", mesh)
bpy.context.collection.objects.link(obj)
"""


def _harness_report(**overrides):
    report = {
        "ok": True,
        "error": None,
        "objects": ["Plate"],
        "vertices": 8,
        "faces": 6,
        "triangles": 12,
        "dimensions": [1.0, 1.0, 0.02],
        "materials": 0,
        "loose_parts": 1,
        "non_manifold_edges": 0,
        "boundary_edges": 0,
        "checks": {"has_mesh": True, "watertight": True, "no_loose_vertices": True,
                   "on_ground": True, "upright": True, "connected": True},
        "layout": {
            "z_min": 0.0, "z_max": 0.02, "on_ground": True,
            "below_ground": False, "floating": False,
            "overlaps": [], "floating_parts": [],
            "support": {"inverted_support": False},
        },
        "warnings": [],
        "renders": ["/tmp/renders/front.png"],
        "blend": "/tmp/scene.blend",
        "seconds": 1.2,
    }
    report.update(overrides)
    return report


def _output(report):
    return "noise\n" + run.MARK_BEGIN + "\n" + json.dumps(report) + "\n" + run.MARK_END + "\nnoise\n"


class FindBlenderTests(unittest.TestCase):
    def test_explicit_path_wins(self):
        with mock.patch("os.path.exists", side_effect=lambda path: path == "/custom/blender"):
            self.assertEqual(run.find_blender("/custom/blender"), "/custom/blender")

    def test_missing_explicit_path_falls_back_to_env(self):
        def exists(path):
            return path == "/env/blender"

        with mock.patch.dict(os.environ, {"BLENDER_BIN": "/env/blender"}, clear=False), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("os.path.exists", side_effect=exists):
            self.assertEqual(run.find_blender("/missing/blender"), "/env/blender")

    def test_project_blender_app_is_before_applications(self):
        local_app = os.path.join(run.ROOT, "Blender.app", "Contents", "MacOS", "Blender")
        candidates = {local_app, "/Applications/Blender.app/Contents/MacOS/Blender"}

        with mock.patch.dict(os.environ, {"BLENDER_BIN": ""}, clear=False), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("os.path.exists", side_effect=lambda path: path in candidates):
            self.assertEqual(run.find_blender(""), local_app)

    def test_path_lookup_is_last_resort(self):
        with mock.patch.dict(os.environ, {"BLENDER_BIN": ""}, clear=False), \
             mock.patch("shutil.which", return_value="/opt/bin/blender"), \
             mock.patch("os.path.exists", side_effect=lambda path: path == "/opt/bin/blender"):
            self.assertEqual(run.find_blender(""), "/opt/bin/blender")

    def test_no_blender_raises_system_exit(self):
        with mock.patch.dict(os.environ, {"BLENDER_BIN": ""}, clear=False), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("os.path.exists", return_value=False), \
             self.assertRaises(SystemExit) as caught:
            run.find_blender("")
        self.assertIn("Blender not found", str(caught.exception))


class ParseReportTests(unittest.TestCase):
    def test_reads_json_between_markers(self):
        report = {"ok": True, "checks": {"watertight": True}}
        text = "Blender log\n" + run.MARK_BEGIN + "\n" + json.dumps(report) + "\n" + run.MARK_END + "\nmore log"
        self.assertEqual(run.parse_report(text), report)

    def test_noise_before_and_after_markers_is_ignored(self):
        report = {"ok": False, "error": "Traceback"}
        self.assertEqual(run.parse_report(_output(report)), report)

    def test_missing_markers(self):
        self.assertIsNone(run.parse_report("just log output"))
        self.assertIsNone(run.parse_report(run.MARK_BEGIN + '{"ok": true}'))
        self.assertIsNone(run.parse_report('{"ok": true}' + run.MARK_END))

    def test_broken_json_between_markers(self):
        self.assertIsNone(run.parse_report(run.MARK_BEGIN + "\n{\"ok\": true,\n" + run.MARK_END))

    def test_empty_between_markers(self):
        self.assertIsNone(run.parse_report(run.MARK_BEGIN + "\n" + run.MARK_END))

    def test_escaped_braces_and_unicode_survive(self):
        report = {"ok": True, "error": None, "warnings": ["Größe: 1 m {ok}"]}
        raw = run.MARK_BEGIN + "\n" + json.dumps(report, ensure_ascii=False) + "\n" + run.MARK_END
        self.assertEqual(run.parse_report(raw), report)

    def test_non_object_json_is_rejected(self):
        for raw in ("[]", '"text"', "42", "null", "true"):
            with self.subTest(raw=raw):
                text = run.MARK_BEGIN + "\n" + raw + "\n" + run.MARK_END
                self.assertIsNone(run.parse_report(text))

    def test_empty_or_none_output_is_rejected(self):
        self.assertIsNone(run.parse_report(""))
        self.assertIsNone(run.parse_report(None))
        self.assertIsNone(run.parse_report(123))

    def test_bytes_output_and_non_utf8_bytes_are_handled(self):
        report = {"ok": True, "warnings": ["Größe"]}
        text = _output(report)
        self.assertEqual(run.parse_report(text.encode("utf-8")), report)
        broken = (run.MARK_BEGIN + "\n" + json.dumps(report) + "\n" + run.MARK_END).encode("utf-8")
        broken = broken.replace(b"Gr", b"\xff\xfe")
        self.assertIsNone(run.parse_report(broken))

    def test_non_finite_report_values_are_rejected(self):
        for raw in (
            '{"ok": true, "z_min": NaN}',
            '{"ok": true, "value": Infinity}',
            '{"ok": true, "value": -Infinity}',
            '{"ok": true, "value": 1e999}',
            '{"ok": true, "layout": {"z_min": NaN}}',
        ):
            with self.subTest(raw=raw):
                text = run.MARK_BEGIN + "\n" + raw + "\n" + run.MARK_END
                self.assertIsNone(run.parse_report(text))


class PrintSummaryTests(unittest.TestCase):
    def _summary(self, report):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            run.print_summary(report, "/tmp/out", "/tmp/model.py")
        return out.getvalue()

    def test_passing_report_prints_ok(self):
        text = self._summary(_harness_report())
        self.assertIn("Build: /tmp/model.py", text)
        self.assertIn("objects:    1 (Plate)", text)
        self.assertIn("dimensions: 1.000 x 1.000 x 40.000 m".replace("40.000", "0.020"), text)
        self.assertIn("manifold:   yes", text)
        self.assertIn("on ground: yes", text)
        self.assertIn("renders:    1 -> /tmp/out/renders", text)
        self.assertIn("time:       1.2 s", text)
        self.assertIn("  OK", text)

    def test_failed_check_prints_fail_and_list(self):
        report = _harness_report(
            non_manifold_edges=4,
            checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True,
                    "on_ground": True, "upright": True, "connected": True},
        )
        text = self._summary(report)
        self.assertIn("manifold:   NO (non-manifold edges: 4, boundary: 0)", text)
        self.assertIn("failed checks: watertight", text)
        self.assertIn("  FAIL", text)
        self.assertNotIn("  OK", text)

    def test_layout_flags_upside_down_floating_and_overlap_counts(self):
        report = _harness_report(layout={
            "z_min": 0.2, "z_max": 0.8, "on_ground": False,
            "overlaps": [{"a": "A", "b": "B"}],
            "floating_parts": [{"name": "Top.0"}],
            "support": {"inverted_support": True},
        })
        text = self._summary(report)
        self.assertIn("on ground: NO (UPSIDE DOWN)", text)
        self.assertIn("overlapping part pairs: 1", text)
        self.assertIn("floating parts: 1", text)

    def test_warnings_are_printed(self):
        report = _harness_report(warnings=["model floats 0.500 m above the ground plane"])
        text = self._summary(report)
        self.assertIn("warning:    model floats 0.500 m above the ground plane", text)

    def test_error_report_prints_last_error_lines_and_fail(self):
        error = "\n".join(f"line {index}" for index in range(20)) + "\nRuntimeError: boom"
        text = self._summary(_harness_report(error=error, ok=False, objects=[]))
        self.assertIn("ERROR: the build script failed:", text)
        self.assertIn("RuntimeError: boom", text)
        self.assertIn("line 19", text)
        self.assertNotIn("line 7", text)
        self.assertIn("  FAIL", text)
        self.assertNotIn("objects:", text)

    def test_nonzero_blender_exit_is_printed_as_failure(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            run.print_summary(_harness_report(), "/tmp/out", "/tmp/model.py", blender_returncode=2)
        text = out.getvalue()
        self.assertIn("blender:    exit code 2", text)
        self.assertIn("  FAIL", text)
        self.assertNotIn("  OK", text)

    def test_malformed_report_fields_do_not_crash(self):
        text = self._summary({
            "ok": True,
            "objects": [1, None],
            "dimensions": ["x", None],
            "checks": None,
            "layout": {"z_min": "abc", "overlaps": "no", "floating_parts": None, "support": []},
            "warnings": "not a list",
            "renders": None,
            "seconds": "soon",
        })
        self.assertIn("Build: /tmp/model.py", text)
        self.assertIn("objects:    2 (1, None)", text)
        self.assertIn("dimensions: 0.000 x 0.000 x 0.000 m", text)
        self.assertIn("  OK", text)

    def test_non_finite_numbers_in_summary_do_not_crash(self):
        text = self._summary(
            _harness_report(dimensions=[float("nan"), float("inf"), 1.0],
                            seconds=float("inf"),
                            layout={"z_min": float("nan"), "z_max": float("inf"),
                                    "on_ground": False, "support": {"inverted_support": False}}),
        )
        self.assertIn("dimensions: 0.000 x 0.000 x 1.000 m", text)
        self.assertIn("time:       0.0 s", text)
        self.assertIn("z_min=0.000 m, z_max=0.000 m", text)


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.script = os.path.join(self.tmp.name, "model.py")
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(SCRIPT)
        self.out = os.path.join(self.tmp.name, "out")

    def _run(self, argv, *, report=None, stdout="", stderr="", returncode=0, side_effect=None,
             communicate_exc=None):
        fake_proc = None
        if side_effect is None:
            stdout = _output(report) if report is not None else stdout
            fake_proc = _FakeProcess(stdout, stderr, returncode, communicate_exc)
            patched = mock.patch.object(run.subprocess, "Popen", return_value=fake_proc)
        else:
            patched = mock.patch.object(run.subprocess, "Popen", side_effect=side_effect)
        with patched as fake_run, \
             mock.patch.object(run, "find_blender", return_value="/bin/blender"), \
             mock.patch.object(run.sys, "argv", ["run.py"] + argv), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            try:
                code = run.main()
            except SystemExit as exc:
                code = exc
        fake_run.process = fake_proc
        return code, out.getvalue(), err.getvalue(), fake_run

    def test_success_returns_zero_writes_report_and_builds_command(self):
        report = _harness_report()
        code, out, _, fake_run = self._run(
            [self.script, "--out", self.out, "--res", "64", "--samples", "2", "--timeout", "90"],
            report=report,
        )
        self.assertEqual(code, 0)
        self.assertIn("  OK", out)
        with open(os.path.join(self.out, "report.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), report)
        cmd, kwargs = fake_run.call_args
        cmd = cmd[0]
        self.assertEqual(cmd[0], "/bin/blender")
        self.assertIn("--background", cmd)
        self.assertIn("--factory-startup", cmd)
        self.assertEqual(cmd[cmd.index("--python") + 1], os.path.join(run.HERE, "blender_harness.py"))
        separator = cmd.index("--")
        self.assertEqual(cmd[separator + 1:], [self.script, self.out, "64", "2"])
        self.assertTrue(kwargs.get("start_new_session"))
        self.assertEqual(fake_run.process.communicate_timeout, 90)
        self.assertEqual(cmd[cmd.index("--python-exit-code") + 1], "1")

    def test_failed_check_returns_one_and_keeps_report(self):
        report = _harness_report(
            checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True,
                    "on_ground": True, "upright": True, "connected": True},
        )
        code, out, _, _ = self._run([self.script, "--out", self.out], report=report)
        self.assertEqual(code, 1)
        self.assertIn("failed checks: watertight", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "report.json")))

    def test_report_not_ok_returns_one(self):
        code, _, _, _ = self._run([self.script, "--out", self.out],
                                  report=_harness_report(ok=False))
        self.assertEqual(code, 1)

    def test_report_with_error_returns_one(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out],
            report=_harness_report(ok=False, error="Traceback\nRuntimeError: boom"),
        )
        self.assertEqual(code, 1)
        self.assertIn("RuntimeError: boom", out)

    def test_no_report_prints_output_tail_and_returns_one(self):
        code, out, err, _ = self._run(
            [self.script, "--out", self.out],
            stdout="Blender crashed hard", stderr="Segmentation fault", returncode=139,
        )
        self.assertEqual(code, 1)
        self.assertIn("Blender crashed hard", err)
        self.assertIn("Segmentation fault", err)
        self.assertIn("FAIL: no report from Blender", out)
        self.assertFalse(os.path.exists(os.path.join(self.out, "report.json")))

    def test_broken_report_json_returns_one(self):
        code, out, err, _ = self._run(
            [self.script, "--out", self.out],
            stdout=run.MARK_BEGIN + "\n{broken\n" + run.MARK_END,
        )
        self.assertEqual(code, 1)
        self.assertIn("FAIL: no report from Blender", out)

    def test_timeout_is_reported_and_returns_one(self):
        exc = subprocess.TimeoutExpired(cmd="blender", timeout=5, output="partial log", stderr="some err")
        code, out, err, fake_run = self._run(
            [self.script, "--out", self.out, "--timeout", "5"], communicate_exc=exc,
        )
        self.assertEqual(code, 1)
        self.assertIn("partial log", err)
        self.assertIn("FAIL: no report from Blender", out)
        self.assertIn("timed out after 5s", out)
        self.assertIn("killed", out)
        self.assertIn("exit code", out)
        self.assertEqual(fake_run.process.communicate_timeout, 5)
        self.assertTrue(fake_run.process.terminated)

    def test_diagnose_only_prints_preflight_json_and_returns_zero(self):
        report = _harness_report()
        code, out, _, _ = self._run([self.script, "--out", self.out, "--diagnose-only"], report=report)
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["script"], self.script)
        self.assertEqual(summary["out_dir"], self.out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "report.json")))

    def test_diagnose_only_failure_returns_one_with_failed_check(self):
        report = _harness_report(
            checks={"has_mesh": True, "watertight": True, "no_loose_vertices": True,
                    "on_ground": False, "upright": True, "connected": True},
            layout={"z_min": -0.2, "z_max": 0.6, "on_ground": False,
                    "below_ground": True, "floating": False,
                    "overlaps": [], "floating_parts": [],
                    "support": {"inverted_support": False}},
        )
        code, out, _, _ = self._run([self.script, "--out", self.out, "--diagnose-only"], report=report)
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["on_ground"])

    def test_diagnose_only_build_error_returns_one(self):
        report = {"ok": False, "error": "RuntimeError: boom", "objects": [], "checks": {},
                  "warnings": [], "layout": {}, "dimensions": []}
        code, out, _, _ = self._run([self.script, "--out", self.out, "--diagnose-only"], report=report)
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed"], ["build"])
        self.assertEqual(summary["error"], "RuntimeError: boom")

    def test_missing_script_file_raises_system_exit(self):
        missing = os.path.join(self.tmp.name, "nope.py")
        code, _, _, fake_run = self._run([missing, "--out", self.out])
        self.assertIsInstance(code, SystemExit)
        self.assertIn("build script not found", str(code))
        fake_run.assert_not_called()

    def test_missing_blender_raises_system_exit(self):
        with mock.patch.object(run, "find_blender", side_effect=SystemExit("Blender not found.")), \
             mock.patch.object(run.sys, "argv", ["run.py", self.script, "--out", self.out]):
            with self.assertRaises(SystemExit):
                run.main()

    def test_report_with_non_object_json_returns_one_and_writes_nothing(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out],
            stdout=run.MARK_BEGIN + "\n[]\n" + run.MARK_END,
        )
        self.assertEqual(code, 1)
        self.assertIn("FAIL: no report from Blender", out)
        self.assertFalse(os.path.exists(os.path.join(self.out, "report.json")))

    def test_stale_report_is_removed_when_no_new_report_arrives(self):
        os.makedirs(self.out)
        stale = os.path.join(self.out, "report.json")
        with open(stale, "w", encoding="utf-8") as handle:
            handle.write('{"ok": true}')
        code, out, _, _ = self._run(
            [self.script, "--out", self.out],
            stdout="Blender crashed", returncode=1,
        )
        self.assertEqual(code, 1)
        self.assertIn("FAIL: no report from Blender", out)
        self.assertFalse(os.path.exists(stale))

    def test_nonzero_blender_exit_fails_even_with_ok_report(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out],
            report=_harness_report(), returncode=2,
        )
        self.assertEqual(code, 1)
        self.assertIn("exit code 2", out)
        self.assertIn("  FAIL", out)
        self.assertNotIn("  OK", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "report.json")))

    def test_subprocess_oserror_returns_one_with_clear_message(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out],
            side_effect=PermissionError("not executable"),
        )
        self.assertEqual(code, 1)
        self.assertIn("no report from Blender", out)
        self.assertIn("could not start Blender", out)
        self.assertIn("not executable", out)

    def test_report_write_error_returns_one(self):
        with mock.patch.object(run, "write_report", return_value="could not write report.json: disk full"):
            code, out, _, _ = self._run([self.script, "--out", self.out], report=_harness_report())
        self.assertEqual(code, 1)
        self.assertIn("FAIL: could not write report.json: disk full", out)

    def test_out_folder_is_a_file_raises_system_exit(self):
        with open(self.out, "w", encoding="utf-8") as handle:
            handle.write("x")
        code, _, _, fake_run = self._run([self.script, "--out", self.out])
        self.assertIsInstance(code, SystemExit)
        self.assertIn("cannot create output folder", str(code))
        fake_run.assert_not_called()

    def test_json_mode_prints_only_clean_json_on_success(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--json"], report=_harness_report(),
        )
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "run")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["script"], self.script)
        self.assertEqual(summary["out_dir"], self.out)
        self.assertEqual(summary["blender_returncode"], 0)
        self.assertNotIn("Build:", out)
        self.assertNotIn("  OK", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "report.json")))

    def test_json_mode_failed_check_stays_clean_json(self):
        report = _harness_report(
            checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True,
                    "on_ground": True, "upright": True, "connected": True},
        )
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--json"], report=report,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["watertight"])
        self.assertIsNone(summary["error"])
        self.assertNotIn("FAIL:", out)

    def test_json_mode_nonzero_exit_is_clean_json_failure(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--json"],
            report=_harness_report(), returncode=2,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["blender_returncode"], 2)

    def test_json_mode_no_report_is_clean_json_failure(self):
        code, out, err, _ = self._run(
            [self.script, "--out", self.out, "--json"],
            stdout="Blender crashed hard", stderr="Segmentation fault", returncode=139,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["build"])
        self.assertIn("no report from Blender", summary["error"])
        self.assertIn("Blender exit code 139", summary["error"])
        self.assertEqual(summary["blender_returncode"], 139)
        self.assertNotIn("FAIL:", out)
        self.assertIn("Blender crashed hard", err)
        self.assertIn("Segmentation fault", err)

    def test_json_mode_subprocess_oserror_is_clean_json_failure(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--json"],
            side_effect=FileNotFoundError("missing binary"),
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertIn("could not start Blender", summary["error"])
        self.assertIsNone(summary["blender_returncode"])

    def test_diagnose_only_no_report_prints_json_and_returns_one(self):
        code, out, err, _ = self._run(
            [self.script, "--out", self.out, "--diagnose-only"],
            stdout="Blender crashed hard", stderr="Segmentation fault", returncode=139,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "preflight")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["build"])
        self.assertIn("no report from Blender", summary["error"])
        self.assertNotIn("FAIL:", out)
        self.assertIn("Blender crashed hard", err)

    def test_diagnose_only_nonzero_blender_exit_marks_failure(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--diagnose-only"],
            report=_harness_report(), returncode=2,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertIn("blender_exit", summary["failed"])
        self.assertEqual(summary["blender_returncode"], 2)

    def test_json_mode_invalid_numeric_args_return_clean_json(self):
        cases = [
            (["--res", "0"], "--res"),
            (["--samples", "-1"], "--samples"),
            (["--timeout", "0"], "--timeout"),
            (["--res", "abc"], "invalid int value"),
        ]
        for extra, expected in cases:
            with self.subTest(extra=extra):
                code, out, _, fake_run = self._run(
                    [self.script, "--out", self.out, "--json", *extra],
                )
                self.assertEqual(code, 1)
                summary = json.loads(out)
                self.assertFalse(summary["ok"])
                self.assertIn(expected, summary["error"])
                fake_run.assert_not_called()

    def test_non_json_invalid_numeric_arg_exits_before_blender(self):
        code, _, _, fake_run = self._run([self.script, "--res", "abc"])
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(code.code, 2)
        fake_run.assert_not_called()

    def test_json_mode_missing_script_returns_clean_json(self):
        missing = os.path.join(self.tmp.name, "nope.py")
        code, out, _, fake_run = self._run([missing, "--json"])
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertFalse(summary["ok"])
        self.assertIn("build script not found", summary["error"])
        fake_run.assert_not_called()

    def test_json_mode_missing_blender_returns_clean_json(self):
        with mock.patch.object(run, "find_blender", side_effect=SystemExit("Blender not found.")), \
             mock.patch.object(run.sys, "argv", ["run.py", self.script, "--out", self.out, "--json"]), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.stderr", new_callable=io.StringIO):
            code = run.main()
        self.assertEqual(code, 1)
        summary = json.loads(out.getvalue())
        self.assertIn("Blender not found", summary["error"])

    def test_json_mode_out_folder_file_returns_clean_json(self):
        with open(self.out, "w", encoding="utf-8") as handle:
            handle.write("x")
        code, out, _, fake_run = self._run([self.script, "--out", self.out, "--json"])
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertIn("cannot create output folder", summary["error"])
        fake_run.assert_not_called()

    def test_json_mode_decode_and_value_errors_are_clean_json(self):
        cases = [
            (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte"), "could not decode Blender output"),
            (ValueError("embedded null byte"), "could not start Blender"),
        ]
        for exc, expected in cases:
            with self.subTest(exc=type(exc).__name__):
                code, out, _, _ = self._run(
                    [self.script, "--out", self.out, "--json"], side_effect=exc,
                )
                self.assertEqual(code, 1)
                summary = json.loads(out)
                self.assertFalse(summary["ok"])
                self.assertIn(expected, summary["error"])

    def test_non_finite_report_between_markers_is_rejected_cleanly(self):
        code, out, _, _ = self._run(
            [self.script, "--out", self.out, "--json"],
            stdout=run.MARK_BEGIN + '\n{"ok": true, "value": NaN}\n' + run.MARK_END,
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertIn("no report from Blender", summary["error"])

    def test_diagnose_only_invalid_args_return_clean_json(self):
        code, out, _, fake_run = self._run(
            [self.script, "--out", self.out, "--diagnose-only", "--res", "0"],
        )
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["stage"], "preflight")
        self.assertIn("--res", summary["error"])
        fake_run.assert_not_called()

    def test_default_out_dir_uses_script_stem(self):
        fake = _FakeProcess(_output(_harness_report()), "", 0)
        with mock.patch.object(run, "find_blender", return_value="/bin/blender"), \
             mock.patch.object(run.subprocess, "Popen", return_value=fake), \
             mock.patch.object(run, "HERE", self.tmp.name), \
             mock.patch.object(run.sys, "argv", ["run.py", self.script]), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            code = run.main()
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "out", "model", "report.json")))


class _FakeProcess:
    def __init__(self, stdout="", stderr="", returncode=0, timeout_exc=None):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.timeout_exc = timeout_exc
        self.communicate_timeout = None
        self.terminated = False
        self.killed = False
        self.pid = 999999999

    def communicate(self, timeout=None):
        self.communicate_timeout = timeout
        if self.timeout_exc is not None:
            raise self.timeout_exc
        return self.stdout, self.stderr

    def poll(self):
        return self.returncode if self.timeout_exc is None else None

    def wait(self, timeout=None):
        if self.timeout_exc is not None:
            self.returncode = -15
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9


class HangingBlenderTimeoutTests(unittest.TestCase):
    def test_fake_hanging_blender_is_killed_and_partial_png_removed(self):
        if os.name != "posix":
            self.skipTest("process group kill test needs POSIX")
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            fake_blender = os.path.join(tmp, "fake_blender.py")
            _write_executable(fake_blender, FAKE_HANGING_BLENDER)
            out = os.path.join(tmp, "out")
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "run.py"), script,
                    "--out", out, "--blender", fake_blender,
                    "--timeout", "1", "--res", "64", "--samples", "2", "--json",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertFalse(summary["ok"])
            self.assertIn("timed out after 1s", summary["error"])
            self.assertIn("killed", summary["error"])
            self.assertIn("exit code", summary["error"])
            self.assertIsNotNone(summary["blender_returncode"])
            self.assertIn("incomplete render", summary["error"])
            self.assertFalse(os.path.exists(os.path.join(out, "renders", "front.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "report.json")))
            with open(os.path.join(out, "child.pid"), encoding="utf-8") as handle:
                child_pid = int(handle.read().strip())
            alive = True
            deadline = time.time() + 3
            while time.time() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                except PermissionError:
                    break
                time.sleep(0.1)
            if alive:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except OSError:
                    pass
            self.assertFalse(alive, f"child process {child_pid} survived the timeout")


class WriteReportTests(unittest.TestCase):
    def test_writes_indented_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            error = run.write_report(tmp, {"ok": True, "error": None})
            self.assertIsNone(error)
            with open(os.path.join(tmp, "report.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"ok": True, "error": None})

    def test_open_error_returns_message_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("builtins.open", side_effect=OSError("disk full")):
            error = run.write_report(tmp, {"ok": True})
        self.assertIn("could not write report.json", error)
        self.assertIn("disk full", error)

    def test_unserializable_report_returns_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            error = run.write_report(tmp, {"bad": {1, 2}})
        self.assertIn("could not write report.json", error)

    def test_non_finite_report_returns_message_instead_of_invalid_json(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                error = run.write_report(tmp, {"ok": True, "layout": {"z_min": value}})
                self.assertIn("could not write report.json", error)
                self.assertFalse(os.path.exists(os.path.join(tmp, "report.json")))


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderRepairTest(unittest.TestCase):
    """Real Blender: rules fixer repairs an open, floating plane to a clean final.py."""

    def test_loop_repairs_floating_open_script_and_final_passes_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = os.path.join(tmp, "floating_plane.py")
            with open(start, "w", encoding="utf-8") as handle:
                handle.write(FLOATING_OPEN_SCRIPT)
            out_dir = os.path.join(tmp, "loop")

            argv = [
                "loop.py", start, "--out", out_dir, "--fixer", "rules",
                "--max-rounds", "4", "--res", "64", "--samples", "2", "--timeout", "180",
            ]
            env = dict(os.environ, BLENDER_BIN=BLENDER)
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(loop.sys, "argv", argv), \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                code = loop.main()
            log = out.getvalue()

            self.assertEqual(code, 0, log)
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["stop_reason"], "all checks passed")
            self.assertEqual(len(history["rounds"]), 2)
            first, second = history["rounds"]
            self.assertFalse(first["passed"])
            self.assertFalse(first["checks"]["watertight"])
            self.assertFalse(first["checks"]["on_ground"])
            self.assertTrue(second["passed"])
            self.assertTrue(all(second["checks"].values()))
            self.assertIn("Round 1/4: FAIL (watertight, on_ground)", log)
            self.assertIn("Round 2/4: PASS", log)

            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertTrue(report["ok"])
            self.assertIsNone(report["error"])
            self.assertTrue(all(report["checks"].values()))
            self.assertAlmostEqual(report["layout"]["z_min"], 0.0, places=3)
            self.assertTrue(report["layout"]["on_ground"])

            final_path = os.path.join(out_dir, "final.py")
            with open(final_path, encoding="utf-8") as handle:
                final_text = handle.read()
            self.assertIn(loop.RULE_BEGIN, final_text)
            self.assertIn("SOLIDIFY", final_text)
            self.assertIn(loop.RULE_STATE_PREFIX, final_text)
            with open(os.path.join(out_dir, "round_2", "build.py"), encoding="utf-8") as handle:
                self.assertEqual(final_text, handle.read())
            with open(start, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FLOATING_OPEN_SCRIPT)

            final_out = os.path.join(tmp, "final_run")
            proc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "run.py"), final_path,
                 "--out", final_out, "--blender", BLENDER,
                 "--res", "64", "--samples", "2", "--timeout", "180"],
                capture_output=True, text=True, timeout=240,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            with open(os.path.join(final_out, "report.json"), encoding="utf-8") as handle:
                final_report = json.load(handle)
            self.assertTrue(final_report["ok"])
            self.assertTrue(all(final_report["checks"].values()))


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderTimeoutTests(unittest.TestCase):
    def test_real_blender_is_stopped_after_short_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "hang.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import time\ntime.sleep(30)\n")
            out = os.path.join(tmp, "out")
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "run.py"), script,
                    "--out", out, "--blender", BLENDER,
                    "--timeout", "1", "--res", "64", "--samples", "2", "--json",
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertFalse(summary["ok"])
            self.assertIn("timed out after 1s", summary["error"])
            self.assertIn("killed", summary["error"])
            self.assertIsNotNone(summary["blender_returncode"])
            self.assertFalse(os.path.exists(os.path.join(out, "report.json")))
            renders_dir = os.path.join(out, "renders")
            if os.path.isdir(renders_dir):
                self.assertEqual(
                    [name for name in os.listdir(renders_dir) if name.endswith(".png")], []
                )


if __name__ == "__main__":
    unittest.main()
