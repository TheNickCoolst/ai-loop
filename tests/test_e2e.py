"""Mocked end-to-end test: text description -> build script -> repair cycle -> vision judge.

A local fake OpenAI-compatible HTTP server answers both requests:
  /v1/chat/completions        text LLM (first script + script repairs)
  /v1/vision/chat/completions vision judge (looks at the renders)
Blender is mocked (run_round returns harness-style reports built with the real
geometry_diag code), everything else is the real from_text / loop / judge path.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geometry_diag  # noqa: E402

DESCRIPTION = "a simple wooden table with four legs"

VALID_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17
             + b"\x00\x00\x00\x00IEND\xaeB`\x82")

BROKEN_SCRIPT = """import bpy
# broken table: tabletop at the bottom, one leg floating in the air
print("broken")
"""

FIXED_SCRIPT = """import bpy
# fixed table: tabletop on top, four legs from z = 0
print("fixed")
"""

FIXED_SCRIPT_2 = """import bpy
# second fix after the vision judge complained
print("fixed again")
"""


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


loop = _load("ai_e2e_loop", "loop.py")
from_text = _load("ai_e2e_from_text", "from_text.py")


def shell(name, mn, mx):
    return {"name": name, "bbox_min": list(mn), "bbox_max": list(mx)}


def broken_table_shells():
    """Grounded but upside down table (top slab at the bottom) with one floating leg."""
    shells = [shell("Top.0", (-0.5, -0.5, 0.0), (0.5, 0.5, 0.06))]
    for i, (x, y) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42))):
        shells.append(shell(f"Leg{i}.{i + 1}", (x - 0.04, y - 0.04, 0.06), (x + 0.04, y + 0.04, 0.72)))
    shells.append(shell("Leg3.4", (-0.46, 0.38, 0.9), (-0.38, 0.46, 0.96)))
    return shells


def clean_table_shells():
    shells = [shell("Top", (-0.5, -0.5, 0.72), (0.5, 0.5, 0.78))]
    for i, (x, y) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42))):
        shells.append(shell(f"Leg{i}", (x - 0.04, y - 0.04, 0.0), (x + 0.04, y + 0.04, 0.72)))
    return shells


def make_report(shells, objects):
    lo = [min(s["bbox_min"][axis] for s in shells) for axis in range(3)]
    hi = [max(s["bbox_max"][axis] for s in shells) for axis in range(3)]
    layout = geometry_diag.diagnose(lo, hi, shells)
    checks = {
        "has_mesh": True,
        "watertight": True,
        "no_loose_vertices": True,
        "on_ground": layout["on_ground"],
        "upright": not layout["support"]["inverted_support"],
        "connected": not layout["floating_parts"],
    }
    warnings = geometry_diag.layout_warnings(layout)
    if len(shells) > len(objects):
        warnings = [f"model has {len(shells)} separate shells for {len(objects)} objects"] + warnings
    return {
        "ok": True,
        "error": None,
        "objects": objects,
        "materials": 1,
        "vertices": 40,
        "faces": 30,
        "triangles": 60,
        "loose_parts": len(shells),
        "non_manifold_edges": 0,
        "boundary_edges": 0,
        "loose_vertices": 0,
        "degenerate_faces": 0,
        "bbox_min": lo,
        "bbox_max": hi,
        "dimensions": [round(hi[axis] - lo[axis], 4) for axis in range(3)],
        "layout": layout,
        "checks": checks,
        "warnings": warnings,
    }


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.server.requests.append({"path": self.path, "body": body})
        if "vision" in self.path:
            queue = self.server.vision_replies
        else:
            queue = self.server.text_replies
        reply = queue.pop(0) if queue else "{}"
        data = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class FakeOpenAITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
        cls.server.requests = []
        cls.server.text_replies = []
        cls.server.vision_replies = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.llm_url = base + "/v1"
        cls.vision_url = base + "/v1/vision"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        self.server.requests.clear()
        self.server.text_replies = []
        self.server.vision_replies = []
        self.cfg = {"url": self.llm_url, "model": "fake-text", "key": ""}

    def _text_requests(self):
        return [item for item in self.server.requests if "vision" not in item["path"]]

    def _vision_requests(self):
        return [item for item in self.server.requests if "vision" in item["path"]]

    def _make_renders(self, round_dir):
        renders_dir = os.path.join(round_dir, "renders")
        os.makedirs(renders_dir, exist_ok=True)
        paths = []
        for name in ("front", "right", "back", "iso"):
            path = os.path.join(renders_dir, name + ".png")
            with open(path, "wb") as handle:
                handle.write(VALID_PNG)
            paths.append(path)
        return paths

    def _run_loop(self, out_dir, start_script, reports, *extra):
        calls = {"n": 0}

        def fake_round(script_path, round_dir, args):
            index = min(calls["n"], len(reports) - 1)
            calls["n"] += 1
            report = json.loads(json.dumps(reports[index]))
            report["renders"] = self._make_renders(round_dir)
            return report

        argv = [
            "loop.py", start_script, "--out", out_dir, "--fixer", "llm",
            "--task", DESCRIPTION, "--max-rounds", "4", "--target-size", "1.0",
            "--llm-url", self.llm_url, "--llm-model", "fake-text",
            "--judge-url", self.vision_url, "--judge-model", "fake-vision",
            "--min-score", "7",
        ] + list(extra)
        with mock.patch.object(loop, "run_round", side_effect=fake_round), \
             mock.patch.object(loop.sys, "argv", argv):
            code = loop.main()
        return code, calls["n"]

    def test_chat_completion_retries_timeout_against_mock_server(self):
        self.server.text_replies = ["recovered"]
        real_urlopen = urllib.request.urlopen
        calls = {"n": 0}

        def flaky(request, timeout=0):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise TimeoutError("timed out")
            return real_urlopen(request, timeout=timeout)

        cfg = {"url": self.llm_url, "model": "fake-text", "key": ""}
        with mock.patch("urllib.request.urlopen", side_effect=flaky), \
                mock.patch("time.sleep"):
            content = loop.chat_completion(cfg, "sys", "user")
        self.assertEqual(content, "recovered")
        self.assertEqual(calls["n"], 3)
        requests = self._text_requests()
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["body"]["model"], "fake-text")

    def test_full_text_to_3d_cycle_repairs_layout_then_judge_passes(self):
        broken = make_report(broken_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        clean = make_report(clean_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        self.assertEqual(broken["checks"]["on_ground"], True)
        self.assertEqual(broken["checks"]["upright"], False)
        self.assertEqual(broken["checks"]["connected"], False)
        self.assertTrue(all(clean["checks"].values()))
        self.assertEqual(clean["layout"]["floating_parts"], [])

        self.server.text_replies = [
            "```python\n" + BROKEN_SCRIPT + "```",   # first script from the text LLM
            "```python\n" + FIXED_SCRIPT + "```",    # repair after round 1
        ]
        self.server.vision_replies = [
            json.dumps({"matches": True, "score": 9, "problems": [], "fix": ""}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            # Step 1: text LLM writes the first script (as from_text.py does).
            code, reason = from_text.generate_script(DESCRIPTION, self.cfg, 1.0)
            self.assertIsNone(reason)
            self.assertEqual(code.strip(), BROKEN_SCRIPT.strip())
            start_script = os.path.join(tmp, "start.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(code)

            # Step 2: repair loop: round 1 broken layout -> round 2 clean -> judge PASS.
            exit_code, rounds = self._run_loop(out_dir, start_script, [broken, clean])

            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                final_script = handle.read()

        self.assertEqual(exit_code, 0)
        self.assertEqual(rounds, 2)
        self.assertTrue(history["passed"])
        self.assertIn("vision judge agrees", history["stop_reason"])
        self.assertEqual(len(history["rounds"]), 2)
        self.assertIsNone(history["rounds"][0]["judge"])
        self.assertFalse(history["rounds"][0]["passed"])
        self.assertEqual(history["rounds"][1]["judge"]["score"], 9)
        self.assertTrue(history["rounds"][1]["passed"])
        self.assertEqual(final_script.strip(), FIXED_SCRIPT.strip())

        # Text LLM was called twice: first script + repair. No judge call in round 1.
        text_requests = self._text_requests()
        self.assertEqual(len(text_requests), 2)
        repair_prompt = text_requests[1]["body"]["messages"][1]["content"]
        self.assertIn(DESCRIPTION, repair_prompt)
        self.assertIn("World-space layout measured by the harness", repair_prompt)
        self.assertIn("BAD (inverted_support)", repair_prompt)
        self.assertIn("BAD (floating_part)", repair_prompt)
        self.assertIn("move Leg3.4 down by 0.180 m to touch Leg2.3", repair_prompt)
        self.assertIn('"on_ground": true', repair_prompt)
        self.assertIn('"connected": false', repair_prompt)
        self.assertIn("checks that must pass", repair_prompt.lower())

        # Vision judge was called once (round 2 only) and got the layout facts.
        vision_requests = self._vision_requests()
        self.assertEqual(len(vision_requests), 1)
        system = vision_requests[0]["body"]["messages"][0]["content"]
        self.assertIn("Measured geometry facts from the build check", system)
        self.assertIn("on_ground: yes", system)
        self.assertIn("upright: yes", system)
        self.assertIn("connected: yes", system)
        self.assertIn("no two parts overlap", system)
        self.assertIn("do NOT ask for a hollow interior", system)
        user_content = vision_requests[0]["body"]["messages"][1]["content"]
        images = [block for block in user_content if block.get("type") == "image_url"]
        self.assertEqual(len(images), 4)
        self.assertIn(DESCRIPTION, user_content[0]["text"])

    def test_judge_rejection_reaches_repair_prompt_and_passes_next_round(self):
        clean = make_report(clean_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        self.server.text_replies = [
            "```python\n" + FIXED_SCRIPT_2 + "```",  # repair after the judge complaint
        ]
        self.server.vision_replies = [
            json.dumps({"matches": False, "score": 4, "problems": ["legs look too thin"],
                        "fix": "make the legs thicker"}),
            json.dumps({"matches": True, "score": 8, "problems": [], "fix": ""}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            start_script = os.path.join(tmp, "start.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(FIXED_SCRIPT)
            # round 1: geometry OK, judge rejects; round 2: geometry OK, judge accepts.
            exit_code, rounds = self._run_loop(out_dir, start_script, [clean, clean])
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                final_script = handle.read()

        self.assertEqual(exit_code, 0)
        self.assertEqual(rounds, 2)
        self.assertTrue(history["passed"])
        self.assertEqual(history["rounds"][0]["judge"]["score"], 4)
        self.assertEqual(history["rounds"][1]["judge"]["score"], 8)
        self.assertEqual(len(self._vision_requests()), 2)
        text_requests = self._text_requests()
        self.assertEqual(len(text_requests), 1)
        # the repair prompt carries the judge verdict AND the layout facts
        repair_prompt = text_requests[0]["body"]["messages"][1]["content"]
        self.assertIn("does NOT match the task", repair_prompt)
        self.assertIn("legs look too thin", repair_prompt)
        self.assertIn("make the legs thicker", repair_prompt)
        self.assertIn("World-space layout measured by the harness", repair_prompt)
        self.assertIn('"on_ground": true', repair_prompt)
        self.assertIn('"upright": true', repair_prompt)
        self.assertIn('"connected": true', repair_prompt)
        self.assertEqual(final_script.strip(), FIXED_SCRIPT_2.strip())

    def test_from_text_passes_judge_layout_and_task_to_loop(self):
        self.server.text_replies = ["```python\n" + BROKEN_SCRIPT + "```"]
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return mock.Mock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            argv = [
                "from_text.py", DESCRIPTION, "--out", out_dir,
                "--llm-url", self.llm_url, "--llm-model", "fake-text",
                "--judge-url", self.vision_url, "--judge-model", "fake-vision",
                "--min-score", "8",
            ]
            with mock.patch.object(from_text.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(from_text.sys, "argv", argv), \
                 mock.patch("sys.stdout"):
                code = from_text.main()
            with open(os.path.join(out_dir, "start.py"), encoding="utf-8") as handle:
                start_script = handle.read()

        self.assertEqual(code, 0)
        self.assertEqual(start_script.strip(), BROKEN_SCRIPT.strip())
        cmd = captured["cmd"]
        self.assertIn("loop.py", cmd[1])
        self.assertIn("--fixer", cmd)
        self.assertEqual(cmd[cmd.index("--fixer") + 1], "llm")
        self.assertEqual(cmd[cmd.index("--task") + 1], DESCRIPTION)
        self.assertEqual(cmd[cmd.index("--llm-url") + 1], self.llm_url)
        self.assertEqual(cmd[cmd.index("--llm-model") + 1], "fake-text")
        self.assertEqual(cmd[cmd.index("--judge-url") + 1], self.vision_url)
        self.assertEqual(cmd[cmd.index("--judge-model") + 1], "fake-vision")
        self.assertEqual(cmd[cmd.index("--min-score") + 1], "8")

    def test_broken_judge_reply_keeps_passing_round_with_judge_error(self):
        clean = make_report(clean_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        self.server.vision_replies = ["I am not sure what I see, sorry!"]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            start_script = os.path.join(tmp, "start.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(FIXED_SCRIPT)
            exit_code, rounds = self._run_loop(out_dir, start_script, [clean])
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            judge_file = os.path.join(out_dir, "round_1", "judge.json")
            self.assertTrue(os.path.exists(judge_file))
            with open(judge_file, encoding="utf-8") as handle:
                judge_data = json.load(handle)

        self.assertEqual(exit_code, 0)
        self.assertEqual(rounds, 1)
        self.assertTrue(history["passed"])
        self.assertEqual(history["stop_reason"], "all checks passed")
        self.assertIn("no JSON verdict", history["rounds"][0]["judge"]["error"])
        self.assertEqual(judge_data["error"], history["rounds"][0]["judge"]["error"])
        self.assertEqual(len(self._text_requests()), 0)

    def test_max_rounds_reached_stops_with_failure(self):
        broken = make_report(broken_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        self.server.text_replies = [
            "```python\n" + FIXED_SCRIPT + "```",
            "```python\n" + FIXED_SCRIPT_2 + "```",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            start_script = os.path.join(tmp, "start.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(BROKEN_SCRIPT)
            # geometry stays broken, so the loop runs into --max-rounds 2
            exit_code, rounds = self._run_loop(
                out_dir, start_script, [broken, broken], "--max-rounds", "2"
            )
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                final_script = handle.read()

        self.assertEqual(exit_code, 1)
        self.assertEqual(rounds, 2)
        self.assertFalse(history["passed"])
        self.assertEqual(history["stop_reason"], "maximum rounds reached")
        self.assertEqual(len(history["rounds"]), 2)
        self.assertFalse(history["rounds"][0]["passed"])
        self.assertFalse(history["rounds"][1]["passed"])
        self.assertEqual(history["rounds"][0]["fix"], "LLM (fake-text) rewrote the script")
        self.assertIsNone(history["rounds"][1]["fix"])
        # fixer was asked only after round 1, not after the last round
        self.assertEqual(len(self._text_requests()), 1)
        self.assertEqual(final_script.strip(), FIXED_SCRIPT.strip())
        self.assertEqual(len(self._vision_requests()), 0)

    def test_invalid_python_from_llm_fixer_stops_with_reason(self):
        broken = make_report(broken_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        self.server.text_replies = [
            "sorry, I cannot repair this script",
            "```python\nnot valid python at all\n```",
            "{\"matches\": true}",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            start_script = os.path.join(tmp, "start.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(BROKEN_SCRIPT)
            exit_code, rounds = self._run_loop(out_dir, start_script, [broken, broken])
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                final_script = handle.read()

        self.assertEqual(exit_code, 1)
        self.assertEqual(rounds, 1)
        self.assertFalse(history["passed"])
        self.assertEqual(history["stop_reason"], "the LLM reply had no new Python code")
        self.assertEqual(len(history["rounds"]), 1)
        self.assertIsNone(history["rounds"][0]["fix"])
        self.assertEqual(history["rounds"][0]["stop"], "the LLM reply had no new Python code")
        # llm_fix retried three times with a stricter reminder each time
        requests = self._text_requests()
        self.assertEqual(len(requests), 3)
        last_prompt = requests[2]["body"]["messages"][1]["content"]
        self.assertIn("not usable", last_prompt)
        # the broken start script stays untouched
        self.assertEqual(final_script.strip(), BROKEN_SCRIPT.strip())

    def test_from_text_generate_prompt_contains_layout_rules(self):
        self.assertIn("Layout rules", from_text.GENERATE_PROMPT)
        self.assertIn("no part floats", from_text.GENERATE_PROMPT)
        self.assertIn("Orientation check", loop.SYSTEM_PROMPT)


class LoopDiagnoseOnlyJsonTests(unittest.TestCase):
    def _run(self, report):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = os.path.join(tmp.name, "model.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write("import bpy\n# pre-flight model\n")
        out_dir = os.path.join(tmp.name, "out")
        calls = {"round": 0}

        def fake_round(script_path, round_dir, args):
            calls["round"] += 1
            self.assertTrue(os.path.exists(script_path))
            self.assertEqual(os.path.dirname(round_dir), out_dir)
            return json.loads(json.dumps(report))

        argv = ["loop.py", script, "--out", out_dir, "--diagnose-only", "--json"]
        with mock.patch.object(loop, "run_round", side_effect=fake_round), \
             mock.patch.object(loop, "pick_fixer", side_effect=AssertionError("fixer must not run")), \
             mock.patch.object(loop.judge_mod, "judge_renders", side_effect=AssertionError("judge must not run")), \
             mock.patch.object(loop.sys, "argv", argv), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            code = loop.main()
        return code, out.getvalue(), err.getvalue(), out_dir, script, calls

    def test_diagnose_only_json_passes_with_clean_output_and_no_side_artifacts(self):
        report = make_report(clean_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        code, stdout, stderr, out_dir, script, calls = self._run(report)
        self.assertEqual(code, 0)
        self.assertEqual(calls["round"], 1)
        self.assertEqual(stderr, "")
        summary = json.loads(stdout)
        self.assertEqual(summary["stage"], "preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["checks"], {
            "build": True, "on_ground": True, "upright": True,
            "connected": True, "overlaps": True,
        })
        self.assertEqual(summary["script"], script)
        self.assertEqual(summary["out_dir"], out_dir)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "preflight", "build.py")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "history.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "final.py")))
        json.dumps(summary, allow_nan=False)

    def test_diagnose_only_json_fails_with_layout_hint_and_exit_one(self):
        report = make_report(broken_table_shells(), ["Top", "Leg0", "Leg1", "Leg2", "Leg3"])
        code, stdout, stderr, out_dir, _, calls = self._run(report)
        self.assertEqual(code, 1)
        self.assertEqual(calls["round"], 1)
        self.assertEqual(stderr, "")
        summary = json.loads(stdout)
        self.assertEqual(summary["stage"], "preflight")
        self.assertFalse(summary["ok"])
        self.assertIn("upright", summary["failed"])
        self.assertIn("connected", summary["failed"])
        self.assertFalse(summary["checks"]["upright"])
        self.assertFalse(summary["checks"]["connected"])
        moves = [item.get("move", "") for item in summary["layout"]["floating_parts"]]
        self.assertTrue(any("move Leg" in move for move in moves), moves)
        self.assertFalse(os.path.exists(os.path.join(out_dir, "history.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "final.py")))
        json.dumps(summary, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
