"""Mocked unit tests for the world-space layout diagnosis (no Blender needed)."""

import importlib.util
import io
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

import geometry_diag  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


loop = _load("ai_loop_loop_layout", "loop.py")
run = _load("ai_loop_run_layout", "run.py")
batch = _load("ai_loop_batch_layout", "batch_preflight.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


def shell(name, mn, mx):
    return {"name": name, "bbox_min": list(mn), "bbox_max": list(mx)}


def table_shells(*, top_z=0.72, leg_z0=0.0, leg_z1=0.72):
    """A thin tabletop and four thin legs; the legs touch the underside of the top."""
    shells = [shell("Top", (-0.5, -0.5, top_z), (0.5, 0.5, top_z + 0.06))]
    for i, (x, y) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42))):
        shells.append(shell(f"Leg{i}", (x - 0.04, y - 0.04, leg_z0), (x + 0.04, y + 0.04, leg_z1)))
    return shells


def bbox_of(shells):
    lo = [min(s["bbox_min"][axis] for s in shells) for axis in range(3)]
    hi = [max(s["bbox_max"][axis] for s in shells) for axis in range(3)]
    return lo, hi


class DiagnoseTests(unittest.TestCase):
    def test_standing_table_is_on_ground_without_overlaps(self):
        shells = table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertFalse(layout["below_ground"])
        self.assertFalse(layout["floating"])
        self.assertEqual(layout["z_min"], 0.0)
        self.assertEqual(layout["z_max"], 0.78)
        self.assertEqual(layout["overlaps"], [])
        self.assertEqual(len(layout["shells"]), 5)

    def test_model_below_ground_is_flagged(self):
        # upside-down table: top sits at the bottom, legs reach up
        shells = [shell("Top", (-0.5, -0.5, -0.5), (0.5, 0.5, -0.44))]
        shells.append(shell("Leg0", (0.38, 0.38, -0.44), (0.46, 0.46, 0.28)))
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertFalse(layout["on_ground"])
        self.assertTrue(layout["below_ground"])
        self.assertFalse(layout["floating"])
        self.assertEqual(layout["ground_gap"], -0.5)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any("below the ground" in w for w in warnings))

    def test_floating_model_is_flagged(self):
        shells = [shell("Box", (-0.5, -0.5, 0.3), (0.5, 0.5, 0.8))]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["floating"])
        self.assertFalse(layout["below_ground"])
        self.assertFalse(layout["on_ground"])
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any("floats" in w for w in warnings))

    def test_small_gap_within_tolerance_counts_as_on_ground(self):
        shells = [shell("Box", (-0.5, -0.5, 0.005), (0.5, 0.5, 0.505))]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertGreater(layout["ground_tolerance"], 0.005)

    def test_empty_scene_is_not_on_ground(self):
        layout = geometry_diag.diagnose([0, 0, 0], [0, 0, 0], [])
        self.assertFalse(layout["on_ground"])
        self.assertEqual(layout["overlaps"], [])
        self.assertEqual(geometry_diag.layout_warnings(layout), [])

    def test_deep_overlap_between_parts_is_reported(self):
        shells = [
            shell("Top", (-0.5, -0.5, 0.0), (0.5, 0.5, 0.6)),
            shell("Leg0", (0.38, 0.38, 0.0), (0.46, 0.46, 0.7)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertEqual(len(layout["overlaps"]), 1)
        item = layout["overlaps"][0]
        self.assertEqual(item["a"], "Top")
        self.assertEqual(item["b"], "Leg0")
        # leg inside the block: 0.08 * 0.08 * 0.6
        self.assertAlmostEqual(item["volume"], 0.0038, places=4)
        self.assertAlmostEqual(item["ratio"], 0.857, places=2)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any("overlap deeply" in w for w in warnings))

    def test_touching_parts_have_no_overlap(self):
        shells = [
            shell("Top", (-0.5, -0.5, 0.72), (0.5, 0.5, 0.78)),
            shell("Leg0", (0.38, 0.38, 0.0), (0.46, 0.46, 0.72)),
        ]
        self.assertEqual(geometry_diag.find_overlaps(shells), [])

    def test_small_overlap_is_below_ratio_threshold(self):
        shells = [
            shell("Wall", (0.0, -0.5, 0.0), (0.5, 0.5, 1.0)),
            shell("Handle", (0.4, -0.05, 0.4), (0.7, 0.05, 0.6)),
        ]
        # overlap 0.1 * 0.1 * 0.2 = 0.002 against handle volume 0.3 * 0.1 * 0.2 = 0.006
        overlaps = geometry_diag.find_overlaps(shells)
        self.assertEqual(len(overlaps), 1)
        self.assertAlmostEqual(overlaps[0]["ratio"], 0.333, places=2)
        self.assertEqual(geometry_diag.find_overlaps(shells, min_ratio=0.5), [])

    def test_overlap_volume_zero_for_separated_boxes(self):
        self.assertEqual(
            geometry_diag.overlap_volume([0, 0, 0], [1, 1, 1], [2, 0, 0], [3, 1, 1]),
            0.0,
        )

    def test_only_first_shells_are_listed_in_layout(self):
        shells = [shell(f"S{i}", (0, 0, 0), (0.01, 0.01, 0.01)) for i in range(20)]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells, max_shells=4)
        self.assertEqual(len(layout["shells"]), 4)
        self.assertEqual(len(layout["overlaps"]), 8)  # default limit


def _report(**overrides):
    shells = table_shells()
    lo, hi = bbox_of(shells)
    layout = geometry_diag.diagnose(lo, hi, shells)
    report = {
        "ok": True,
        "error": None,
        "objects": ["Top", "Leg0"],
        "dimensions": [1.0, 1.0, 0.78],
        "degenerate_faces": 0,
        "layout": layout,
        "checks": {
            "has_mesh": True, "watertight": True, "no_loose_vertices": True, "on_ground": True,
        },
    }
    report.update(overrides)
    return report


def _misplaced_report(z_min):
    """Report of a model whose lowest point is at z_min instead of 0."""
    shift = z_min
    shells = table_shells()
    shells = [
        shell(s["name"], (s["bbox_min"][0], s["bbox_min"][1], s["bbox_min"][2] + shift),
              (s["bbox_max"][0], s["bbox_max"][1], s["bbox_max"][2] + shift))
        for s in shells
    ]
    lo, hi = bbox_of(shells)
    layout = geometry_diag.diagnose(lo, hi, shells)
    return _report(layout=layout, checks={
        "has_mesh": True, "watertight": True, "no_loose_vertices": True, "on_ground": False,
    })


class _FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.server.requests.append(body)
        data = json.dumps({"choices": [{"message": {"content": self.server.reply}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class RepairPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
        cls.server.requests = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.cfg = {"url": f"http://127.0.0.1:{cls.server.server_address[1]}", "model": "test-model", "key": ""}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        self.server.requests.clear()
        self.server.reply = "```python\nimport bpy\nprint('new')\n```"

    def _prompt(self, report):
        new_text, _ = loop.llm_fix(SCRIPT, report, self.cfg, task="a simple wooden table")
        self.assertIsNotNone(new_text)
        self.assertEqual(len(self.server.requests), 1)
        return self.server.requests[0]["messages"][1]["content"]

    def test_prompt_contains_layout_numbers_and_part_boxes(self):
        prompt = self._prompt(_report())
        self.assertIn("World-space layout measured by the harness", prompt)
        self.assertIn("z_min = 0.0 m", prompt)
        self.assertIn("z_max = 0.78 m", prompt)
        self.assertIn("OK: the lowest point touches the ground plane", prompt)
        self.assertIn("No two parts overlap", prompt)
        self.assertIn("Top: min=(-0.5, -0.5, 0.72) max=(0.5, 0.5, 0.78)", prompt)
        self.assertIn("Leg0:", prompt)
        self.assertIn("Use these numbers instead of guessing", prompt)

    def test_below_ground_prompt_tells_model_to_move_up(self):
        prompt = self._prompt(_misplaced_report(-0.5))
        self.assertIn("goes 0.500 m BELOW the ground plane", prompt)
        self.assertIn("Move every part UP by +0.500 m", prompt)
        self.assertNotIn("OK: the lowest point touches", prompt)

    def test_floating_prompt_tells_model_to_move_down(self):
        prompt = self._prompt(_misplaced_report(0.25))
        self.assertIn("floats 0.250 m ABOVE the ground plane", prompt)
        self.assertIn("Move every part DOWN by 0.250 m", prompt)

    def test_overlaps_are_listed_in_prompt(self):
        report = _report()
        report["layout"]["overlaps"] = [
            {"a": "Top", "b": "Leg0", "volume": 0.0038, "ratio": 0.79},
        ]
        prompt = self._prompt(report)
        self.assertIn("Top and Leg0: overlap volume 0.0038 m^3 (79% of the smaller part)", prompt)

    def test_prompt_without_layout_still_works(self):
        report = _report()
        report["layout"] = {}
        prompt = self._prompt(report)
        self.assertNotIn("World-space layout", prompt)
        self.assertIn("Checks that must pass", prompt)

    def test_report_json_in_prompt_includes_layout(self):
        prompt = self._prompt(_report())
        self.assertIn('"layout"', prompt)
        self.assertIn('"on_ground": true', prompt)


def upright_table_shells():
    """Normal table: thin top at the top (z 0.72..0.78), four thin legs from z = 0."""
    return table_shells()


def upside_down_table_shells():
    """Flipped table: top slab at the bottom (z -0.5..-0.44), four legs pointing up."""
    shells = [shell("Top", (-0.5, -0.5, -0.5), (0.5, 0.5, -0.44))]
    for i, (x, y) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42))):
        shells.append(shell(f"Leg{i}", (x - 0.04, y - 0.04, -0.44), (x + 0.04, y + 0.04, 0.28)))
    return shells


def chair_shells():
    """Chair: four legs at the bottom, seat and backrest at the top."""
    shells = [shell("Seat", (-0.25, -0.25, 0.44), (0.25, 0.25, 0.50))]
    for i, (x, y) in enumerate(((0.21, 0.21), (0.21, -0.21), (-0.21, 0.21), (-0.21, -0.21))):
        shells.append(shell(f"Leg{i}", (x - 0.025, y - 0.025, 0.0), (x + 0.025, y + 0.025, 0.44)))
    shells.append(shell("Back", (-0.25, 0.22, 0.50), (0.25, 0.26, 1.0)))
    return shells


def mug_like_shells(push=0.0):
    """Mug body (cylinder box) and a handle ring box pushed into the wall by `push` meters."""
    body = shell("MugBody.0", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0))
    x_center = 0.60 - push
    handle = shell(
        "MugBody.1",
        (x_center - 0.315, -0.055, 0.205),
        (x_center + 0.315, 0.055, 0.835),
    )
    return [body, handle]


class SupportHeuristicTests(unittest.TestCase):
    def test_upright_table_is_not_inverted(self):
        shells = upright_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        support = layout["support"]
        self.assertTrue(support["evaluated"])
        self.assertFalse(support["inverted_support"])
        self.assertGreater(support["top_area"], support["bottom_area"])
        self.assertAlmostEqual(support["bottom_area"], 4 * 0.08 * 0.08, places=4)
        self.assertAlmostEqual(support["top_area"], 1.0, places=4)
        self.assertEqual(support["bottom_parts"], 4)
        self.assertGreaterEqual(support["top_parts"], 1)
        self.assertFalse(any("inverted_support" in w for w in geometry_diag.layout_warnings(layout)))

    def test_upside_down_table_is_flagged(self):
        shells = upside_down_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        support = layout["support"]
        self.assertTrue(support["evaluated"])
        self.assertTrue(support["inverted_support"])
        self.assertAlmostEqual(support["bottom_area"], 1.0, places=4)
        self.assertAlmostEqual(support["top_area"], 4 * 0.08 * 0.08, places=4)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any(w.startswith("inverted_support:") for w in warnings))

    def test_upside_down_table_that_is_grounded_is_still_flagged(self):
        # shifted so z_min = 0: on_ground is true, only the support test sees the flip
        shells = upside_down_table_shells()
        shells = [
            shell(s["name"], (s["bbox_min"][0], s["bbox_min"][1], s["bbox_min"][2] + 0.5),
                  (s["bbox_max"][0], s["bbox_max"][1], s["bbox_max"][2] + 0.5))
            for s in shells
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertTrue(layout["support"]["inverted_support"])

    def test_upright_chair_is_not_inverted(self):
        shells = chair_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["support"]["evaluated"])
        self.assertFalse(layout["support"]["inverted_support"])

    def test_two_part_mug_is_not_judged(self):
        shells = mug_like_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        support = layout["support"]
        self.assertFalse(support["evaluated"])
        self.assertFalse(support["inverted_support"])
        self.assertEqual(support["parts"], 2)

    def test_tall_top_does_not_false_alarm_on_narrow_base(self):
        # a pedestal: small foot at the bottom, wide top -> upright, no alarm
        shells = [
            shell("Foot", (-0.1, -0.1, 0.0), (0.1, 0.1, 0.03)),
            shell("Stem", (-0.03, -0.03, 0.03), (0.03, 0.03, 0.7)),
            shell("Top", (-0.5, -0.5, 0.7), (0.5, 0.5, 0.74)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["support"]["evaluated"])
        self.assertFalse(layout["support"]["inverted_support"])


class HandleOverlapThresholdTests(unittest.TestCase):
    def _mug_layout(self, push):
        shells = mug_like_shells(push)
        lo, hi = bbox_of(shells)
        return geometry_diag.diagnose(lo, hi, shells)

    def test_example_mug_handle_does_not_trigger_deep_overlap_warning(self):
        # real numbers from the example mug: overlap 0.0114 m^3, 26% of the handle box
        layout = self._mug_layout(0.0)
        overlaps = layout["overlaps"]
        self.assertEqual(len(overlaps), 1)
        item = overlaps[0]
        self.assertAlmostEqual(item["volume"], 0.0114, places=3)
        self.assertAlmostEqual(item["ratio"], 0.26, places=2)
        self.assertLess(item["size_ratio"], 0.5)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertFalse(any("overlap deeply" in w for w in warnings))
        self.assertFalse(any("MugBody" in w for w in warnings))

    def test_deeper_pushed_handle_still_has_no_false_alarm(self):
        # handle pushed 0.2 m into the body: box overlap ratio ~0.58, still under threshold
        layout = self._mug_layout(0.2)
        item = layout["overlaps"][0]
        self.assertGreater(item["ratio"], 0.4)
        self.assertLess(item["ratio"], geometry_diag.DEFAULT_STRONG_OVERLAP_RATIO)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertFalse(any("overlap deeply" in w for w in warnings))

    def test_handle_pushed_far_into_body_does_warn(self):
        # handle mostly buried: box overlap ratio above 0.6 -> real problem
        layout = self._mug_layout(0.5)
        item = layout["overlaps"][0]
        self.assertGreaterEqual(item["ratio"], geometry_diag.DEFAULT_STRONG_OVERLAP_RATIO)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any("overlap deeply" in w for w in warnings))

    def test_two_similar_sized_parts_do_not_warn_even_with_high_overlap(self):
        shells = [
            shell("A", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            shell("B", (0.35, 0.0, 0.0), (1.35, 1.0, 1.0)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        item = layout["overlaps"][0]
        self.assertAlmostEqual(item["ratio"], 0.65, places=2)
        self.assertAlmostEqual(item["size_ratio"], 1.0, places=2)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertFalse(any("overlap deeply" in w for w in warnings))


class InvertedPromptTests(RepairPromptTests):
    """Reuse the fake LLM server from RepairPromptTests."""

    def _inverted_report(self):
        shells = upside_down_table_shells()
        # shift up so it stands on the ground: only the support check fails
        shells = [
            shell(s["name"], (s["bbox_min"][0], s["bbox_min"][1], s["bbox_min"][2] + 0.5),
                  (s["bbox_max"][0], s["bbox_max"][1], s["bbox_max"][2] + 0.5))
            for s in shells
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        return _report(layout=layout, checks={
            "has_mesh": True, "watertight": True, "no_loose_vertices": True,
            "on_ground": True, "upright": False,
        })

    def test_inverted_report_puts_inverted_support_into_prompt(self):
        prompt = self._prompt(self._inverted_report())
        self.assertIn("inverted_support", prompt)
        self.assertIn("the model stands UPSIDE DOWN", prompt)
        self.assertIn("Turn the model the right way up", prompt)
        self.assertIn("tabletop is the highest part", prompt)

    def test_upright_table_prompt_reports_orientation_ok(self):
        prompt = self._prompt(_report())
        self.assertIn("Orientation OK", prompt)
        self.assertNotIn("BAD (inverted_support)", prompt)


class InvertedLoopTests(unittest.TestCase):
    def test_rules_fixer_stops_on_upside_down_table(self):
        shells = upside_down_table_shells()
        shells = [
            shell(s["name"], (s["bbox_min"][0], s["bbox_min"][1], s["bbox_min"][2] + 0.5),
                  (s["bbox_max"][0], s["bbox_max"][1], s["bbox_max"][2] + 0.5))
            for s in shells
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout, checks={
            "has_mesh": True, "watertight": True, "no_loose_vertices": True,
            "on_ground": True, "upright": False,
        })
        new_text, reason = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNone(new_text)
        self.assertIn("no rule matches", reason)
        floating = loop.signature(report)
        upright = loop.signature(_report())
        self.assertNotEqual(floating, upright)


class GroundRuleFixTests(unittest.TestCase):
    def test_floating_report_gets_ground_shift_block(self):
        report = _misplaced_report(0.3)
        new_text, desc = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("_o.location.z -= _min_z", new_text)
        self.assertIn("ground", desc)
        self.assertTrue(new_text.startswith(SCRIPT.rstrip()))

    def test_grounded_report_needs_no_ground_fix(self):
        self.assertIsNone(loop.rule_fix(SCRIPT, _report(), 1.0)[0])

    def test_second_fix_replaces_first_ground_block(self):
        once, _ = loop.rule_fix(SCRIPT, _misplaced_report(0.3), 1.0)
        size_report = _misplaced_report(0.3)
        size_report["dimensions"] = [0.2, 0.2, 0.156]
        twice, _ = loop.rule_fix(once, size_report, 1.0)
        self.assertEqual(twice.count(loop.RULE_BEGIN), 1)
        self.assertEqual(twice.count("_min_z"), 3)
        self.assertIn("_fix_target = 1.0", twice)

    def test_rule_block_omits_ground_code_by_default(self):
        block = loop.build_rule_block(cleanup=False, solidify=False, scale=False, target_size=1.0)
        self.assertNotIn("_min_z", block)
        with_ground = loop.build_rule_block(
            cleanup=False, solidify=False, scale=False, target_size=1.0, ground=True
        )
        self.assertIn("_min_z", with_ground)

    def test_signature_changes_with_ground_state(self):
        grounded = loop.signature(_report())
        floating = loop.signature(_misplaced_report(0.3))
        self.assertNotEqual(grounded, floating)

    def test_layout_only_report_without_on_ground_check_is_fixed(self):
        report = _misplaced_report(0.3)
        del report["checks"]["on_ground"]
        new_text, desc = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("_min_z", new_text)
        self.assertIn("ground", desc)


class GroundLoopIntegrationTests(unittest.TestCase):
    def test_loop_repairs_floating_model_then_passes(self):
        floating = _misplaced_report(0.3)
        floating["layout"] = dict(floating["layout"])
        grounded = _report()
        reports = [floating, grounded]
        calls = {"n": 0}

        def fake_round(script_path, round_dir, args):
            index = min(calls["n"], len(reports) - 1)
            calls["n"] += 1
            return reports[index]

        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            out = os.path.join(tmp, "out")
            argv = ["loop.py", script, "--out", out, "--max-rounds", "3", "--fixer", "rules"]
            with mock.patch.object(loop, "run_round", side_effect=fake_round), \
                 mock.patch.object(loop, "pick_fixer", return_value=("rules", None)), \
                 mock.patch.object(loop.sys, "argv", argv):
                code = loop.main()
            self.assertEqual(code, 0)
            self.assertEqual(calls["n"], 2)
            with open(os.path.join(out, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertIn("ground", history["rounds"][0]["fix"])
            with open(os.path.join(out, "final.py"), encoding="utf-8") as handle:
                final = handle.read()
            self.assertIn("_min_z", final)


if __name__ == "__main__":
    unittest.main()


def floating_table_shells():
    """Table whose top floats 0.20 m above the legs (legs stand on z = 0)."""
    shells = [shell("Top", (-0.5, -0.5, 0.92), (0.5, 0.5, 0.98))]
    for i, (x, y) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42))):
        shells.append(shell(f"Leg{i}", (x - 0.04, y - 0.04, 0.0), (x + 0.04, y + 0.04, 0.72)))
    return shells


def floating_handle_shells(gap=0.15):
    """Mug body on the ground and a handle that hangs in the air beside it."""
    body = shell("MugBody.0", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0))
    x0 = 0.45 + gap
    handle = shell("MugBody.1", (x0, -0.055, 0.4), (x0 + 0.63, 0.055, 0.7))
    return [body, handle]


class FloatingPartTests(unittest.TestCase):
    def test_floating_tabletop_is_reported_with_down_hint(self):
        shells = floating_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertFalse(layout["support"]["inverted_support"])
        floating = layout["floating_parts"]
        self.assertEqual(len(floating), 1)
        item = floating[0]
        self.assertEqual(item["name"], "Top")
        self.assertEqual(item["parts"], ["Top"])
        self.assertEqual(item["toward"], "Leg0")
        self.assertAlmostEqual(item["gap"], 0.2, places=3)
        self.assertEqual(item["axis"], "z")
        self.assertEqual(item["direction"], "down")
        self.assertEqual(item["move"], "move Top down by 0.200 m to touch Leg0")
        self.assertTrue(layout["connectivity"]["evaluated"])
        # the four legs stand apart under the floating top: 4 grounded parts + 1 floating part
        self.assertEqual(layout["connectivity"]["components"], 5)
        self.assertEqual(layout["connectivity"]["grounded_components"], 4)
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any(w.startswith("floating_part: Top") for w in warnings))
        self.assertTrue(any("move Top down by 0.200 m" in w for w in warnings))

    def test_floating_handle_gets_sideways_hint(self):
        shells = floating_handle_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertFalse(layout["support"]["inverted_support"])
        floating = layout["floating_parts"]
        self.assertEqual(len(floating), 1)
        item = floating[0]
        self.assertEqual(item["name"], "MugBody.1")
        self.assertEqual(item["axis"], "x")
        self.assertEqual(item["direction"], "-x")
        self.assertAlmostEqual(item["gap"], 0.15, places=3)
        self.assertEqual(item["move"], "move MugBody.1 in -X by 0.150 m to touch MugBody.0")
        warnings = geometry_diag.layout_warnings(layout)
        self.assertTrue(any(w.startswith("floating_part: MugBody.1") for w in warnings))

    def test_attached_handle_is_connected(self):
        shells = [
            shell("MugBody.0", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0)),
            shell("MugBody.1", (0.285, -0.055, 0.205), (0.915, 0.055, 0.835)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertEqual(layout["floating_parts"], [])
        self.assertEqual(layout["connectivity"]["components"], 1)
        self.assertEqual(layout["connectivity"]["grounded_components"], 1)
        self.assertFalse(any("floating_part" in w for w in geometry_diag.layout_warnings(layout)))

    def test_standing_table_and_chair_are_connected(self):
        for shells in (upright_table_shells(), chair_shells()):
            lo, hi = bbox_of(shells)
            layout = geometry_diag.diagnose(lo, hi, shells)
            self.assertEqual(layout["floating_parts"], [])
            self.assertEqual(layout["connectivity"]["components"], 1)

    def test_small_gap_within_tolerance_counts_as_connected(self):
        shells = table_shells(top_z=0.725, leg_z1=0.72)
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertEqual(layout["floating_parts"], [])

    def test_gap_above_tolerance_is_floating(self):
        # height 0.84 m -> contact tolerance max(0.01, 2% * 0.84) = 0.0168 m
        shells = table_shells(top_z=0.78, leg_z1=0.72)  # gap 0.06 m
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertEqual(layout["connectivity"]["tolerance"], 0.0168)
        self.assertEqual(len(layout["floating_parts"]), 1)
        self.assertEqual(layout["floating_parts"][0]["name"], "Top")

    def test_whole_floating_model_does_not_report_parts(self):
        shells = [shell("Box", (-0.5, -0.5, 0.3), (0.5, 0.5, 0.8))]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["floating"])
        self.assertEqual(layout["floating_parts"], [])
        self.assertEqual(layout["connectivity"]["grounded_components"], 0)

    def test_chain_of_floating_parts_counts_as_one_component(self):
        # top and a side part touch each other, both float above the legs
        shells = floating_table_shells() + [shell("Bar", (0.5, -0.05, 0.92), (0.7, 0.05, 0.98))]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        floating = layout["floating_parts"]
        self.assertEqual(len(floating), 1)
        self.assertEqual(floating[0]["parts"], ["Top", "Bar"])
        self.assertEqual(floating[0]["name"], "Top, Bar")
        self.assertIn("move Top, Bar down by 0.200 m", floating[0]["move"])


class FloatingPromptTests(RepairPromptTests):
    def _floating_report(self):
        shells = floating_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        return _report(layout=layout, checks={
            "has_mesh": True, "watertight": True, "no_loose_vertices": True,
            "on_ground": True, "upright": True, "connected": False,
        })

    def test_prompt_names_floating_part_and_move(self):
        prompt = self._prompt(self._floating_report())
        self.assertIn("BAD (floating_part)", prompt)
        self.assertIn("Top: gap 0.2 m to Leg0", prompt)
        self.assertIn("move Top down by 0.200 m to touch Leg0", prompt)
        self.assertNotIn("Connectivity OK", prompt)

    def test_connected_model_prompt_reports_connectivity_ok(self):
        prompt = self._prompt(_report())
        self.assertIn("Connectivity OK", prompt)
        self.assertNotIn("BAD (floating_part)", prompt)


class FloatingLoopTests(unittest.TestCase):
    def test_signature_changes_with_floating_parts(self):
        shells = floating_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout)
        ok_sig = loop.signature(_report())
        floating_sig = loop.signature(report)
        self.assertNotEqual(ok_sig, floating_sig)
        self.assertEqual(loop.signature(report), floating_sig)
        # a floating part changes the layout signature even with the same checks
        same_checks = _report(layout=layout, checks=_report()["checks"])
        self.assertNotEqual(loop.signature(same_checks), loop.signature(_report()))

    def test_rules_fixer_moves_floating_whole_object(self):
        shells = floating_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout, checks={
            "has_mesh": True, "watertight": True, "no_loose_vertices": True,
            "on_ground": True, "upright": True, "connected": False,
        })
        moves = loop.floating_obj_moves(report)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["objects"], ["Top"])
        self.assertAlmostEqual(moves[0]["delta"][2], -0.2, places=3)
        new_text, reason = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("move Top down by 0.200 m", reason)
        self.assertIn("_o.location.z += _d[2]", new_text)
        self.assertIn("['Top']", new_text)
        # applying the fix a second time replaces the block instead of stacking it
        again, _ = loop.rule_fix(new_text, report, 1.0)
        self.assertEqual(again.count(loop.RULE_BEGIN), 1)
        self.assertEqual(again.count("_fix_moves ="), 1)

    def test_floating_moves_use_sideways_vector(self):
        shells = [
            shell("Cup.0", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0)),
            shell("Handle.0", (0.6, -0.055, 0.4), (1.23, 0.055, 0.7)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout, objects=["Cup", "Handle"], loose_parts=2, checks=dict(ALL_OK, connected=False))
        moves = loop.floating_obj_moves(report)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["objects"], ["Handle"])
        self.assertAlmostEqual(moves[0]["delta"][0], -0.15, places=3)
        self.assertAlmostEqual(moves[0]["delta"][2], 0.0, places=3)
        self.assertIn("move Handle.0 in -X by 0.150 m to touch Cup.0", moves[0]["move"])
        new_text, reason = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNotNone(new_text)
        self.assertIn("in -X by 0.150 m", reason)
        self.assertIn("_o.location.x += _d[0]", new_text)

    def test_rules_fixer_refuses_part_of_multi_shell_object(self):
        # handle floats, mug body is grounded, both are shells of one object
        shells = floating_handle_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout, objects=["MugBody"], loose_parts=2,
                         checks=dict(ALL_OK, connected=False))
        self.assertEqual(loop.floating_obj_moves(report), [])
        new_text, reason = loop.rule_fix(SCRIPT, report, 1.0)
        self.assertIsNone(new_text)
        self.assertIn("cannot be moved by the rules fixer", reason)

    def test_floating_moves_skipped_when_shell_list_is_truncated(self):
        shells = floating_table_shells()
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        report = _report(layout=layout, objects=["Top", "Leg0"], loose_parts=20,
                         checks=dict(ALL_OK, connected=False))
        self.assertEqual(loop.floating_obj_moves(report), [])

    def test_no_moves_for_connected_model(self):
        self.assertEqual(loop.floating_obj_moves(_report(checks=dict(ALL_OK))), [])


class BatchPreflightTests(unittest.TestCase):
    def _summary(self, ok, failed=()):
        return json.dumps({
            "stage": "preflight", "ok": ok, "failed": list(failed),
            "checks": {}, "warnings": [], "layout": {},
        })

    def test_batch_all_ok_uses_own_out_folder_and_diagnose_only(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        scripts = [os.path.join(tmp.name, "a.py"), os.path.join(tmp.name, "b.py")]
        for script in scripts:
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return mock.Mock(stdout=self._summary(True), stderr="", returncode=0)

        with mock.patch.object(batch.subprocess, "run", side_effect=fake_run):
            summary = batch.batch(scripts, os.path.join(tmp.name, "out"))
        self.assertTrue(summary["stage"], "batch_preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["failed"], [])
        self.assertEqual(len(calls), 2)
        self.assertIn("--diagnose-only", calls[0])
        self.assertIn(os.path.join(tmp.name, "out", "a"), calls[0])
        self.assertIn(os.path.join(tmp.name, "out", "b"), calls[1])
        json.dumps(summary)

    def test_batch_lists_failed_script(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        scripts = [os.path.join(tmp.name, "a.py"), os.path.join(tmp.name, "b.py")]
        outputs = [self._summary(True), self._summary(False, ["connected"])]
        with mock.patch.object(batch.subprocess, "run", side_effect=[
            mock.Mock(stdout=out, stderr="", returncode=0) for out in outputs
        ]):
            summary = batch.batch(scripts, os.path.join(tmp.name, "out"))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["failed"], [{"script": scripts[1], "failed": ["connected"]}])

    def test_batch_handles_output_without_json(self):
        with mock.patch.object(batch.subprocess, "run",
                               return_value=mock.Mock(stdout="FAIL: no report from Blender", stderr="", returncode=1)):
            result = batch.preflight_script("x.py", "/tmp/x")
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed"], ["no_json"])
        self.assertIn("no report", result["error"])

    def test_main_exit_codes_and_human_output(self):
        ok_summary = {"ok": True, "count": 1, "passed": 1, "failed": [],
                      "scripts": [{"script": "example_table.py", "ok": True, "warnings": []}]}
        with mock.patch.object(batch, "find_scripts", return_value=["example_table.py"]), \
             mock.patch.object(batch, "batch", return_value=ok_summary), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 0)
        self.assertIn("example_table.py: OK", out.getvalue())
        self.assertIn("1/1 OK", out.getvalue())

        bad_summary = {"ok": False, "count": 1, "passed": 0, "failed": [{"script": "x.py", "failed": ["connected"]}],
                       "scripts": [{"script": "x.py", "ok": False, "failed": ["connected"], "warnings": ["floating_part: Top.0"]}]}
        with mock.patch.object(batch, "find_scripts", return_value=["x.py"]), \
             mock.patch.object(batch, "batch", return_value=bad_summary), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 1)
        self.assertIn("x.py: FAIL (connected)", out.getvalue())
        self.assertIn("warning: floating_part: Top.0", out.getvalue())
        self.assertIn("0/1 OK", out.getvalue())

    def test_main_with_json_flag_prints_full_summary(self):
        payload = {"ok": True, "count": 1, "passed": 1, "failed": [], "scripts": [{"script": "x.py", "ok": True}]}
        with mock.patch.object(batch, "find_scripts", return_value=["x.py"]), \
             mock.patch.object(batch, "batch", return_value=payload), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main(["--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), payload)

    def test_main_without_matching_scripts_fails(self):
        with mock.patch.object(batch, "find_scripts", return_value=[]), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = batch.main([])
        self.assertEqual(code, 1)
        self.assertIn("no scripts found", out.getvalue())

    def test_find_scripts_expands_glob_and_dedupes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("a.py", "b.py", "note.txt"):
            with open(os.path.join(tmp.name, name), "w", encoding="utf-8") as handle:
                handle.write("x = 1\n")
        found = batch.find_scripts([os.path.join(tmp.name, "*.py"), os.path.join(tmp.name, "a.py")])
        self.assertEqual(sorted(os.path.basename(path) for path in found), ["a.py", "b.py"])


def _grounded_shells(shells, shift=0.5):
    return [
        shell(s["name"], (s["bbox_min"][0], s["bbox_min"][1], s["bbox_min"][2] + shift),
              (s["bbox_max"][0], s["bbox_max"][1], s["bbox_max"][2] + shift))
        for s in shells
    ]


def _preflight_report(shells, checks=None):
    lo, hi = bbox_of(shells)
    layout = geometry_diag.diagnose(lo, hi, shells)
    report = _report(layout=layout)
    if checks is not None:
        report["checks"] = checks
    return report


ALL_OK = {
    "has_mesh": True, "watertight": True, "no_loose_vertices": True,
    "on_ground": True, "upright": True, "connected": True,
}


class PreflightTests(unittest.TestCase):
    def test_clean_table_passes_preflight(self):
        report = _preflight_report(table_shells(), dict(ALL_OK))
        summary = geometry_diag.preflight_report(report)
        self.assertEqual(summary["stage"], "preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(set(summary["checks"]), {"build", "on_ground", "upright", "connected", "overlaps"})
        self.assertTrue(all(summary["checks"].values()))
        self.assertEqual(summary["layout"]["overlap_pairs"], 0)
        self.assertEqual(summary["layout"]["floating_parts"], [])
        json.dumps(summary)

    def test_inverted_grounded_table_fails_only_upright(self):
        shells = _grounded_shells(upside_down_table_shells())
        checks = dict(ALL_OK, upright=False)
        summary = geometry_diag.preflight_report(_preflight_report(shells, checks))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["upright"])
        self.assertTrue(summary["checks"]["on_ground"])
        self.assertFalse(summary["checks"]["upright"])
        self.assertTrue(summary["checks"]["connected"])
        self.assertTrue(any("inverted_support" in w for w in summary["warnings"]))

    def test_floating_tabletop_fails_only_connected(self):
        shells = floating_table_shells()
        checks = dict(ALL_OK, connected=False)
        summary = geometry_diag.preflight_report(_preflight_report(shells, checks))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["connected"])
        self.assertEqual(summary["layout"]["floating_parts"][0]["name"], "Top")
        self.assertEqual(summary["layout"]["floating_parts"][0]["move"], "move Top down by 0.200 m to touch Leg0")
        json.dumps(summary)

    def test_whole_floating_model_fails_only_on_ground(self):
        shells = [shell("Box", (-0.5, -0.5, 0.3), (0.5, 0.5, 0.8))]
        checks = dict(ALL_OK, on_ground=False)
        summary = geometry_diag.preflight_report(_preflight_report(shells, checks))
        self.assertEqual(summary["failed"], ["on_ground"])
        self.assertEqual(summary["layout"]["floating_parts"], [])

    def test_deep_overlap_fails_overlaps_check(self):
        shells = [
            shell("Top", (-0.5, -0.5, 0.0), (0.5, 0.5, 0.6)),
            shell("Leg0", (0.38, 0.38, 0.0), (0.46, 0.46, 0.7)),
        ]
        summary = geometry_diag.preflight_report(_preflight_report(shells, dict(ALL_OK)))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["overlaps"])
        self.assertEqual(summary["layout"]["overlap_pairs"], 1)
        self.assertEqual(summary["layout"]["deep_overlaps"][0]["a"], "Top")
        self.assertEqual(summary["layout"]["deep_overlaps"][0]["b"], "Leg0")

    def test_mug_handle_overlap_passes_overlaps_check(self):
        shells = mug_like_shells()
        summary = geometry_diag.preflight_report(_preflight_report(shells, dict(ALL_OK)))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["layout"]["overlap_pairs"], 1)
        self.assertEqual(summary["layout"]["deep_overlaps"], [])

    def test_build_error_fails_with_build_only(self):
        summary = geometry_diag.preflight_report({
            "ok": False, "error": "Traceback (most recent call last):\nRuntimeError: boom",
            "objects": [], "checks": {}, "layout": {},
        })
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["build"])
        self.assertFalse(summary["checks"]["build"])
        self.assertEqual(summary["error"], "RuntimeError: boom")

    def test_report_without_harness_checks_uses_layout_facts(self):
        summary = geometry_diag.preflight_report(_preflight_report(floating_table_shells()))
        self.assertEqual(summary["failed"], ["connected"])
        self.assertFalse(summary["layout"]["connected"])
        summary = geometry_diag.preflight_report(_preflight_report(table_shells()))
        self.assertTrue(summary["ok"])

    def test_run_diagnose_only_prints_json_and_returns_exit_code(self):
        cases = [
            (table_shells(), dict(ALL_OK), 0),
            (floating_table_shells(), dict(ALL_OK, connected=False), 1),
        ]
        for shells, checks, expected in cases:
            report = _preflight_report(shells, checks)
            with tempfile.TemporaryDirectory() as tmp:
                script = os.path.join(tmp, "model.py")
                with open(script, "w", encoding="utf-8") as handle:
                    handle.write(SCRIPT)
                with mock.patch.object(run, "find_blender", return_value="blender"), \
                     mock.patch.object(run.subprocess, "run") as fake_run, \
                     mock.patch.object(run, "parse_report", return_value=report), \
                     mock.patch.object(run.sys, "argv", ["run.py", script, "--out", tmp, "--diagnose-only"]), \
                     mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                    fake_run.return_value = mock.Mock(stdout="", stderr="", returncode=0)
                    code = run.main()
            summary = json.loads(out.getvalue())
            self.assertEqual(code, expected)
            self.assertEqual(summary["ok"], expected == 0)
            self.assertEqual(summary["stage"], "preflight")


class DiagnoseOnlyLoopTests(unittest.TestCase):
    def _run(self, report):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = os.path.join(tmp.name, "model.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(SCRIPT)
        out_dir = os.path.join(tmp.name, "out")

        def fake_round(script_path, round_dir, args):
            self.assertTrue(os.path.exists(script_path))
            return report

        argv = ["loop.py", script, "--out", out_dir, "--diagnose-only"]
        with mock.patch.object(loop, "run_round", side_effect=fake_round), \
             mock.patch.object(loop, "pick_fixer", side_effect=AssertionError("pick_fixer must not be called")), \
             mock.patch.object(loop.judge_mod, "judge_renders", side_effect=AssertionError("judge must not be called")), \
             mock.patch.object(loop.sys, "argv", argv), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            code = loop.main()
        return code, json.loads(out.getvalue()), out_dir

    def test_clean_model_preflight_passes_without_fixer_or_judge(self):
        code, summary, out_dir = self._run(_preflight_report(table_shells(), dict(ALL_OK)))
        self.assertEqual(code, 0)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertFalse(os.path.exists(os.path.join(out_dir, "history.json")))

    def test_floating_tabletop_preflight_fails_with_move_hint(self):
        report = _preflight_report(floating_table_shells(), dict(ALL_OK, connected=False))
        code, summary, _ = self._run(report)
        self.assertEqual(code, 1)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["connected"])
        self.assertIn("move Top down by 0.200 m", summary["layout"]["floating_parts"][0]["move"])
        json.dumps(summary)

    def test_inverted_table_preflight_fails_with_upright(self):
        shells = _grounded_shells(upside_down_table_shells())
        report = _preflight_report(shells, dict(ALL_OK, upright=False))
        code, summary, _ = self._run(report)
        self.assertEqual(code, 1)
        self.assertEqual(summary["failed"], ["upright"])
