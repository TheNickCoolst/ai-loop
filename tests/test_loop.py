"""Offline unit tests for ai-loop (no Blender needed)."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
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


run = _load("ai_loop_run", "run.py")
loop = _load("ai_loop_loop", "loop.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


class ParseReportTests(unittest.TestCase):
    def test_reads_report_between_markers(self):
        text = "noise\n" + run.MARK_BEGIN + '\n{"ok": true}\n' + run.MARK_END + "\nnoise"
        self.assertEqual(run.parse_report(text), {"ok": True})

    def test_missing_markers_or_bad_json(self):
        self.assertIsNone(run.parse_report("{}"))
        self.assertIsNone(run.parse_report(run.MARK_BEGIN + "not json" + run.MARK_END))


class ExtractCodeTests(unittest.TestCase):
    def test_takes_fenced_python_block(self):
        reply = "Here:\n```python\nimport bpy\nprint(1)\n```\nDone."
        self.assertEqual(loop.extract_code(reply), "import bpy\nprint(1)\n")

    def test_plain_code_without_fence(self):
        self.assertEqual(loop.extract_code("import bpy\n"), "import bpy\n")

    def test_rejects_reply_without_code(self):
        self.assertIsNone(loop.extract_code("I cannot fix this."))
        self.assertIsNone(loop.extract_code(""))


class RuleBlockTests(unittest.TestCase):
    def test_strip_rule_block_removes_old_fix(self):
        fixed = SCRIPT + "\n" + loop.build_rule_block(
            cleanup=True, solidify=True, scale=True, target_size=1.0
        )
        self.assertIn(loop.RULE_BEGIN, fixed)
        cleaned = loop.strip_rule_block(fixed)
        self.assertNotIn(loop.RULE_BEGIN, cleaned)
        self.assertEqual(cleaned.rstrip(), SCRIPT.rstrip())

    def test_strip_is_idempotent(self):
        fixed = SCRIPT + "\n" + loop.build_rule_block(
            cleanup=False, solidify=True, scale=False, target_size=1.0
        )
        once = loop.strip_rule_block(fixed)
        twice = loop.strip_rule_block(once)
        self.assertEqual(once, twice)

    def test_rule_block_contains_requested_fixes(self):
        block = loop.build_rule_block(cleanup=True, solidify=True, scale=True, target_size=2.0)
        self.assertIn("SOLIDIFY", block)
        self.assertIn("dissolve_degenerate", block)
        self.assertIn("_fix_target = 2.0", block)

    def test_rule_block_omits_unrequested_fixes(self):
        block = loop.build_rule_block(cleanup=False, solidify=False, scale=False, target_size=1.0)
        self.assertNotIn("SOLIDIFY", block)
        self.assertNotIn("dissolve_degenerate", block)
        self.assertNotIn("_fix_target", block)


def _report(**overrides):
    report = {
        "ok": True,
        "error": None,
        "objects": ["Cube"],
        "dimensions": [1.0, 1.0, 1.0],
        "degenerate_faces": 0,
        "checks": {"has_mesh": True, "watertight": True, "no_loose_vertices": True},
    }
    report.update(overrides)
    return report


class RuleFixTests(unittest.TestCase):
    def test_no_fix_for_passing_report(self):
        new_text, reason = loop.rule_fix(SCRIPT, _report(), 1.0)
        self.assertIsNone(new_text)
        self.assertIn("no rule matches", reason)

    def test_script_error_is_not_repaired(self):
        new_text, reason = loop.rule_fix(SCRIPT, _report(error="Traceback"), 1.0)
        self.assertIsNone(new_text)
        self.assertIn("raised an error", reason)

    def test_empty_scene_is_not_repaired(self):
        report = _report(objects=[], checks={"has_mesh": False})
        new_text, reason = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNone(new_text)
        self.assertIn("no mesh object", reason)

    def test_open_mesh_gets_solidify(self):
        report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        new_text, desc = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("SOLIDIFY", new_text)
        self.assertIn("Solidify", desc)
        self.assertTrue(new_text.startswith(SCRIPT.rstrip()))

    def test_loose_vertices_get_cleanup(self):
        report = _report(checks={"has_mesh": True, "watertight": True, "no_loose_vertices": False})
        new_text, desc = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("dissolve_degenerate", new_text)
        self.assertIn("remove loose vertices", desc)

    def test_wrong_size_gets_scaled(self):
        report = _report(dimensions=[0.2, 0.2, 0.2])
        new_text, desc = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("_fix_target = 1.0", new_text)
        self.assertIn("scale model", desc)

    def test_second_fix_replaces_first_block(self):
        open_report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        first, _ = loop.rule_fix(SCRIPT, open_report, 1.0)
        size_report = _report(dimensions=[0.2, 0.2, 0.2])
        second, _ = loop.rule_fix(first, size_report, 1.0)
        self.assertEqual(second.count(loop.RULE_BEGIN), 1)
        self.assertIn("SOLIDIFY", second)
        self.assertIn("_fix_target = 1.0", second)

    def test_later_fix_keeps_earlier_fixes(self):
        open_report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        first, _ = loop.rule_fix(SCRIPT, open_report, 1.0)
        # A later report where watertight passes again must not drop Solidify.
        size_report = _report(dimensions=[0.2, 0.2, 0.2])
        second, _ = loop.rule_fix(first, size_report, 1.0)
        state = loop.read_rule_state(second)
        self.assertTrue(state["solidify"])
        self.assertTrue(state["scale"])
        self.assertFalse(state["ground"])

    def test_floating_moves_accumulate_across_fixes(self):
        report = _report(
            checks={"has_mesh": True, "watertight": True, "no_loose_vertices": True, "connected": False},
            layout={
                "floating_parts": [{
                    "parts": ["Top.0"], "gap_vector": [0.0, 0.0, 0.2],
                    "move": "move Top down by 0.200 m to touch Leg0",
                }],
                "shells": [{"name": "Top.0"}, {"name": "Leg0.1"}],
            },
            objects=["Top", "Leg0"], loose_parts=2,
        )
        first, _ = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIn("_fix_moves", first)
        report2 = json.loads(json.dumps(report))
        report2["layout"]["floating_parts"][0]["gap_vector"] = [0.0, 0.0, 0.05]
        second, _ = loop.rule_fix(first, report2, 1.0)
        state = loop.read_rule_state(second)
        self.assertEqual(state["moves"], [[["Top"], [0.0, 0.0, -0.25]]])


class EvaluatorTests(unittest.TestCase):
    def test_passed_requires_ok_and_all_checks(self):
        self.assertTrue(loop.passed(_report()))
        self.assertFalse(loop.passed(_report(error="boom")))
        self.assertFalse(loop.passed(_report(ok=False)))
        failed = _report(checks={"has_mesh": True, "watertight": False})
        self.assertFalse(loop.passed(failed))

    def test_signature_is_stable_and_sensitive(self):
        first = loop.signature(_report())
        second = loop.signature(_report())
        self.assertEqual(first, second)
        changed = loop.signature(_report(dimensions=[2.0, 2.0, 2.0]))
        self.assertNotEqual(first, changed)
        failed = loop.signature(_report(checks={"has_mesh": True, "watertight": False}))
        self.assertNotEqual(first, failed)


class LoopIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.script = os.path.join(self.tmp.name, "model.py")
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(SCRIPT)
        self.out = os.path.join(self.tmp.name, "out")

    def _run_loop(self, reports, max_rounds=None, fixer="rules"):
        calls = {"n": 0}

        def fake_round(script_path, round_dir, args):
            index = min(calls["n"], len(reports) - 1)
            calls["n"] += 1
            return reports[index]() if callable(reports[index]) else reports[index]

        argv = [
            "loop.py", self.script, "--out", self.out,
            "--max-rounds", str(max_rounds or len(reports) + 1), "--fixer", fixer,
        ]
        with mock.patch.object(loop, "run_round", side_effect=fake_round), \
             mock.patch.object(loop, "pick_fixer", return_value=(fixer, None)), \
             mock.patch.object(loop.sys, "argv", argv):
            code = loop.main()
        with open(os.path.join(self.out, "history.json"), encoding="utf-8") as handle:
            history = json.load(handle)
        return code, calls["n"], history

    def test_passing_first_round_keeps_original_script(self):
        code, calls, history = self._run_loop([_report()])
        self.assertEqual(code, 0)
        self.assertEqual(calls, 1)
        self.assertTrue(history["passed"])
        self.assertEqual(history["stop_reason"], "all checks passed")
        with open(os.path.join(self.out, "final.py"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), SCRIPT)
        with open(self.script, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), SCRIPT)

    def test_rule_fix_repairs_open_mesh_and_passes_next_round(self):
        open_report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        code, calls, history = self._run_loop([open_report, _report()])
        self.assertEqual(code, 0)
        self.assertEqual(calls, 2)
        self.assertEqual(len(history["rounds"]), 2)
        self.assertFalse(history["rounds"][0]["passed"])
        self.assertIn("Solidify", history["rounds"][0]["fix"])
        self.assertTrue(history["rounds"][1]["passed"])
        with open(os.path.join(self.out, "final.py"), encoding="utf-8") as handle:
            final = handle.read()
        self.assertIn(loop.RULE_BEGIN, final)
        self.assertIn("SOLIDIFY", final)
        with open(self.script, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), SCRIPT)

    def test_repeated_failure_stops_without_progress(self):
        open_report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        code, calls, history = self._run_loop([open_report], max_rounds=3)
        self.assertEqual(code, 1)
        self.assertEqual(calls, 2)
        self.assertFalse(history["passed"])
        self.assertIn("no progress", history["stop_reason"])

    def test_script_error_stops_without_fix(self):
        code, calls, history = self._run_loop([_report(error="Traceback (most recent call last):\nRuntimeError")])
        self.assertEqual(code, 1)
        self.assertEqual(calls, 1)
        self.assertIn("raised an error", history["stop_reason"])
        self.assertIsNone(history["rounds"][0]["fix"])

    def test_max_rounds_is_respected(self):
        loose_report = _report(checks={"has_mesh": True, "watertight": True, "no_loose_vertices": False})
        open_report = _report(checks={"has_mesh": True, "watertight": False, "no_loose_vertices": True})
        code, calls, history = self._run_loop([loose_report, open_report], max_rounds=2)
        self.assertEqual(code, 1)
        self.assertEqual(calls, 2)
        self.assertEqual(len(history["rounds"]), 2)
        self.assertEqual(history["stop_reason"], "maximum rounds reached")
        self.assertIsNone(history["rounds"][1]["fix"])


class _FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        status, payload = self.server.reply
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class LlmFixerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
        cls.server.requests = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        self.server.requests.clear()
        self.cfg = {"url": self.url, "model": "test-model", "key": "test-key"}
        self.reply("```python\nimport bpy\nprint('fixed')\n```")

    def reply(self, content=None, status=200):
        if content is None:
            self.server.reply = (status, {"error": {"message": "boom"}})
        else:
            self.server.reply = (status, {"choices": [{"message": {"content": content}}]})

    def test_successful_reply_returns_script_and_sends_full_request(self):
        new_text, desc = loop.llm_fix(SCRIPT, _report(), self.cfg)
        self.assertEqual(new_text, "import bpy\nprint('fixed')\n")
        self.assertIn("test-model", desc)
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/chat/completions")
        self.assertEqual(request["headers"].get("Authorization"), "Bearer test-key")
        self.assertEqual(request["body"]["model"], "test-model")
        messages = request["body"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn(SCRIPT.strip(), messages[1]["content"])
        self.assertIn("watertight", messages[1]["content"])

    def test_trailing_slash_and_version_path_is_normalized(self):
        cfg = {"url": self.url + "/v1/", "model": "test-model", "key": ""}
        new_text, _ = loop.llm_fix(SCRIPT, _report(), cfg)
        self.assertIsNotNone(new_text)
        self.assertEqual(self.server.requests[0]["path"], "/v1/chat/completions")
        self.assertNotIn("Authorization", self.server.requests[0]["headers"])

    def test_unchanged_script_is_not_accepted(self):
        self.reply("```python\n" + SCRIPT.rstrip() + "\n```")
        new_text, reason = loop.llm_fix(SCRIPT, _report(), self.cfg)
        self.assertIsNone(new_text)
        self.assertIn("unchanged", reason)

    def test_reply_without_code_is_rejected(self):
        self.reply("I cannot repair that model.")
        new_text, reason = loop.llm_fix(SCRIPT, _report(), self.cfg)
        self.assertIsNone(new_text)
        self.assertIn("Python code", reason)

    def test_http_error_returns_reason_instead_of_crashing(self):
        self.reply(None, status=500)
        new_text, reason = loop.llm_fix(SCRIPT, _report(), self.cfg)
        self.assertIsNone(new_text)
        self.assertIn("LLM endpoint failed", reason)

    def test_longest_code_block_wins(self):
        reply = (
            "Small:\n```python\nimport os\n```\n"
            "Full:\n```python\nimport bpy\nscene = bpy.context.scene\n```\n"
        )
        self.assertEqual(loop.extract_code(reply), "import bpy\nscene = bpy.context.scene\n")


class FormatLayoutPromptTests(unittest.TestCase):
    def _clean_layout(self):
        return {
            "z_min": 0.0, "z_max": 0.78, "height": 0.78, "ground_tolerance": 0.0156,
            "below_ground": False, "floating": False,
            "support": {
                "evaluated": True, "inverted_support": False, "band_fraction": 0.15,
                "bottom_area": 0.0256, "bottom_parts": 4, "top_area": 1.0, "top_parts": 1,
            },
            "floating_parts": [], "connectivity": {"evaluated": True}, "overlaps": [],
            "shells": [{"name": "Top", "bbox_min": [-0.5, -0.5, 0.72], "bbox_max": [0.5, 0.5, 0.78]}],
        }

    def test_missing_or_empty_layout_returns_empty_text(self):
        self.assertEqual(loop.format_layout_prompt({}), "")
        self.assertEqual(loop.format_layout_prompt(None), "")

    def test_clean_layout_block_has_numbers_and_ok_notes(self):
        text = loop.format_layout_prompt(self._clean_layout())
        self.assertIn("World-space layout measured by the harness", text)
        self.assertIn("z_min = 0.0 m", text)
        self.assertIn("OK: the lowest point touches the ground plane", text)
        self.assertIn("Orientation OK", text)
        self.assertIn("Connectivity OK", text)
        self.assertIn("No two parts overlap", text)
        self.assertIn("Top: min=(-0.5, -0.5, 0.72) max=(0.5, 0.5, 0.78)", text)

    def test_problem_layout_block_lists_inverted_floating_and_overlap(self):
        layout = self._clean_layout()
        layout.update({
            "z_min": 1.75, "floating": True,
            "support": {"evaluated": True, "inverted_support": True, "band_fraction": 0.15,
                        "bottom_area": 1.0, "bottom_parts": 1, "top_area": 0.0064, "top_parts": 1},
            "floating_parts": [{
                "name": "Leg3", "gap": 0.18, "toward": "Leg0", "gap_vector": [0.0, 0.0, 0.18],
                "move": "move Leg3 down by 0.180 m to touch Leg0",
            }],
            "overlaps": [{"a": "Top", "b": "Leg0", "volume": 0.0038, "ratio": 0.857}],
        })
        text = loop.format_layout_prompt(layout)
        self.assertIn("floats 1.750 m ABOVE the ground plane", text)
        self.assertIn("UPSIDE DOWN", text)
        self.assertIn("floating_part", text)
        self.assertIn("move Leg3 down by 0.180 m to touch Leg0", text)
        self.assertIn("Top and Leg0: overlap volume 0.0038 m^3 (86% of the smaller part)", text)


if __name__ == "__main__":
    unittest.main()
