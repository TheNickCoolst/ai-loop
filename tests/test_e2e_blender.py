"""Hybrid end-to-end test: fake text LLM + fake vision judge, real Blender.

from_text.py asks the fake text model for a first script (a floating cube).
loop.py runs it in real Blender, the real harness and geometry_diag measure the
layout failure (the cube floats 1.75 m above the ground). The fake text model
returns a fixed script. Real Blender renders 4 real PNGs. The fake vision judge
receives those real images (base64 PNG data) and returns a green verdict.
The whole test is skipped when no Blender binary is found.
"""

import base64
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from_text = _load("ai_e2e_blender_from_text", "from_text.py")

DESCRIPTION = "a wooden cube"

BROKEN_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()
bmesh.ops.create_cube(bm, size=0.5)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 2.0), verts=bm.verts[:])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("Box")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Box", mesh)
bpy.context.collection.objects.link(obj)
"""

FIXED_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.5), verts=bm.verts[:])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("Box")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Box", mesh)
bpy.context.collection.objects.link(obj)
"""

OPEN_BROKEN_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.5), verts=bm.verts[:])
bm.faces.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES')
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("OpenBox")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("OpenBox", mesh)
bpy.context.collection.objects.link(obj)
"""

GREEN_VERDICT = json.dumps({
    "matches": True,
    "score": 9,
    "problems": [],
    "fix": "",
})

REJECT_VERDICT = json.dumps({
    "matches": False,
    "score": 4,
    "problems": ["legs look too thin"],
    "fix": "make the legs thicker",
})

BROKEN_TABLE_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()


def add_box(cx, cy, cz, sx, sy, sz):
    result = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=result["verts"])
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=result["verts"])


# upside-down table: big tabletop on the ground, legs pointing up
add_box(0.0, 0.0, 0.03, 1.0, 1.0, 0.06)
for x, y in ((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42)):
    add_box(x, y, 0.39, 0.08, 0.08, 0.66)
# fourth leg floats in the air above one of the legs
add_box(0.42, 0.42, 0.93, 0.08, 0.08, 0.06)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("Table")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Table", mesh)
bpy.context.collection.objects.link(obj)
"""

FIXED_TABLE_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()


def add_box(cx, cy, cz, sx, sy, sz):
    result = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=result["verts"])
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=result["verts"])


# upright table: thin tabletop at the top, four legs from z = 0
top_z = 0.72
add_box(0.0, 0.0, top_z + 0.03, 1.0, 1.0, 0.06)
for x, y in ((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42)):
    add_box(x, y, top_z / 2.0, 0.08, 0.08, top_z)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("Table")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Table", mesh)
bpy.context.collection.objects.link(obj)
"""

FIXED_TABLE_THICK_LEGS_SCRIPT = """import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bm = bmesh.new()


def add_box(cx, cy, cz, sx, sy, sz):
    result = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=result["verts"])
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=result["verts"])


# upright table with thicker legs after the vision judge complaint
top_z = 0.72
add_box(0.0, 0.0, top_z + 0.03, 1.0, 1.0, 0.06)
for x, y in ((0.42, 0.42), (0.42, -0.42), (-0.42, 0.42), (-0.42, -0.42)):
    add_box(x, y, top_z / 2.0, 0.10, 0.10, top_z)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("Table")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Table", mesh)
bpy.context.collection.objects.link(obj)
"""


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        if "vision" in self.path:
            queue = self.server.vision_replies
        else:
            queue = self.server.text_replies
        if not queue:
            item = "{}"
        elif len(queue) == 1:
            item = queue[0]
        else:
            item = queue.pop(0)
        status = 200
        raw = None
        extra_headers = {}
        if isinstance(item, dict):
            status = int(item.get("status", 200))
            extra_headers = item.get("headers") or {}
            if "raw_body" in item:
                raw = item["raw_body"]
                if isinstance(raw, str):
                    raw = raw.encode("utf-8")
            elif "reply" in item:
                item = item["reply"]
            else:
                item = "{}"
        if raw is None:
            raw = json.dumps({"choices": [{"message": {"content": item}}]}).encode("utf-8")
        self.server.requests.append({
            "path": self.path, "body": body, "headers": dict(self.headers), "status": status,
        })
        self.send_response(status)
        for name, value in extra_headers.items():
            self.send_header(str(name), str(value))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderTextToModelTests(unittest.TestCase):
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

    def _text_requests(self):
        return [item for item in self.server.requests if "vision" not in item["path"]]

    def _vision_requests(self):
        return [item for item in self.server.requests if "vision" in item["path"]]

    def test_from_text_repairs_layout_with_real_blender_and_judge_sees_pngs(self):
        self.server.text_replies = [
            "Here is the first script:\n```python\n" + BROKEN_SCRIPT + "```\n",
            "Here is the fixed script:\n```python\n" + FIXED_SCRIPT + "```\n",
        ]
        self.server.vision_replies = [GREEN_VERDICT]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            argv = [
                "from_text.py", DESCRIPTION,
                "--out", out_dir,
                "--max-rounds", "3",
                "--res", "64",
                "--samples", "2",
                "--timeout", "180",
                "--llm-url", self.llm_url,
                "--llm-model", "fake-text",
                "--judge-url", self.vision_url,
                "--judge-model", "fake-vision",
                "--min-score", "7",
            ]
            env = dict(os.environ, BLENDER_BIN=BLENDER)
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(from_text.sys, "argv", argv), \
                    redirect_stdout(io.StringIO()) as out:
                code = from_text.main()
            log = out.getvalue()

            self.assertEqual(code, 0, log)
            self.assertIn("Vision judge: fake-vision", log)
            self.assertIn("First script:", log)
            # loop.py runs as a child process: its output goes to the real stdout,
            # so the assertions below check history.json and report.json.

            # Output files from from_text.py
            with open(os.path.join(out_dir, "request.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), DESCRIPTION + "\n")
            with open(os.path.join(out_dir, "start.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), BROKEN_SCRIPT)

            # Round 1: real Blender measured the floating cube.
            with open(os.path.join(out_dir, "round_1", "report.json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertTrue(first["ok"])
            self.assertIsNone(first["error"])
            self.assertEqual(first["dimensions"], [0.5, 0.5, 0.5])
            self.assertFalse(first["checks"]["on_ground"])
            self.assertTrue(first["checks"]["watertight"])
            self.assertFalse(first["layout"]["on_ground"])
            self.assertTrue(first["layout"]["floating"])
            self.assertEqual(first["layout"]["z_min"], 1.75)
            self.assertEqual(len(first["renders"]), 4)
            for path in first["renders"]:
                self.assertTrue(os.path.isfile(path))
                self.assertGreater(os.path.getsize(path), 0)

            # Round 2: real Blender built the fixed cube and rendered 4 real PNGs.
            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(second["ok"])
            self.assertTrue(all(second["checks"].values()), second["checks"])
            self.assertEqual(second["layout"]["z_min"], 0.0)
            self.assertEqual(second["dimensions"], [1.0, 1.0, 1.0])
            self.assertEqual(len(second["renders"]), 4)
            for path in second["renders"]:
                self.assertTrue(os.path.isfile(path))
                with open(path, "rb") as handle:
                    header = handle.read(8)
                self.assertEqual(header, b"\x89PNG\r\n\x1a\n")

            final_path = os.path.join(out_dir, "final.py")
            with open(final_path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_SCRIPT)
            with open(os.path.join(out_dir, "round_2", "build.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_SCRIPT)

            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["judge_model"], "fake-vision")
            self.assertEqual(history["stop_reason"], "all checks passed and the vision judge agrees")
            self.assertEqual(len(history["rounds"]), 2)
            r1, r2 = history["rounds"]
            self.assertFalse(r1["passed"])
            self.assertFalse(r1["checks"]["on_ground"])
            self.assertTrue(any("floats" in warning for warning in r1["warnings"]))
            self.assertIn("LLM (fake-text) rewrote the script", r1["fix"])
            self.assertTrue(r2["passed"])
            self.assertEqual(r2["judge"]["score"], 9)
            self.assertTrue(r2["judge"]["matches"])

            with open(os.path.join(out_dir, "round_2", "judge.json"), encoding="utf-8") as handle:
                saved_verdict = json.load(handle)
            self.assertTrue(saved_verdict["matches"])
            self.assertEqual(saved_verdict["score"], 9)

            # Text LLM: generate prompt, then repair prompt with the real layout numbers.
            text_requests = self._text_requests()
            self.assertEqual(len(text_requests), 2, [r["path"] for r in self.server.requests])
            generate_prompt = text_requests[0]["body"]["messages"][1]["content"]
            self.assertIn(DESCRIPTION, generate_prompt)
            self.assertIn("Target size", generate_prompt)
            repair_prompt = text_requests[1]["body"]["messages"][1]["content"]
            self.assertIn("World-space layout measured by the harness", repair_prompt)
            self.assertIn("z_min = 1.75 m", repair_prompt)
            self.assertIn("floats 1.750 m ABOVE the ground plane", repair_prompt)
            self.assertIn('"on_ground": false', repair_prompt)
            self.assertIn(BROKEN_SCRIPT.strip(), repair_prompt)

            # Vision judge: one call, 4 real PNG images in the user content.
            vision_requests = self._vision_requests()
            self.assertEqual(len(vision_requests), 1)
            vision = vision_requests[0]
            self.assertTrue(vision["path"].endswith("/vision/chat/completions"))
            self.assertEqual(vision["body"]["model"], "fake-vision")
            system = vision["body"]["messages"][0]["content"]
            self.assertIn("Measured geometry facts", system)
            self.assertIn("on_ground: yes", system)
            self.assertIn("connected: yes", system)
            self.assertIn("no two parts overlap", system)
            user_content = vision["body"]["messages"][1]["content"]
            self.assertIn(DESCRIPTION, user_content[0]["text"])
            images = [part for part in user_content if part.get("type") == "image_url"]
            self.assertEqual(len(images), 4)
            for part in images:
                url = part["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/png;base64,"))
                raw = base64.b64decode(url.split(",", 1)[1])
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertGreater(len(raw), 100)


    def test_table_orientation_floating_leg_and_judge_rejection_loop(self):
        table_description = "a simple wooden table with four legs"
        self.server.text_replies = [
            "First table script:\n```python\n" + BROKEN_TABLE_SCRIPT + "```\n",
            "Fixed table script:\n```python\n" + FIXED_TABLE_SCRIPT + "```\n",
            "Thicker legs:\n```python\n" + FIXED_TABLE_THICK_LEGS_SCRIPT + "```\n",
        ]
        self.server.vision_replies = [REJECT_VERDICT, GREEN_VERDICT]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            argv = [
                "from_text.py", table_description,
                "--out", out_dir,
                "--max-rounds", "4",
                "--res", "64",
                "--samples", "2",
                "--timeout", "180",
                "--llm-url", self.llm_url,
                "--llm-model", "fake-text",
                "--judge-url", self.vision_url,
                "--judge-model", "fake-vision",
                "--min-score", "7",
            ]
            env = dict(os.environ, BLENDER_BIN=BLENDER)
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(from_text.sys, "argv", argv), \
                    redirect_stdout(io.StringIO()):
                code = from_text.main()
            self.assertEqual(code, 0)

            # Round 1: upside-down table + floating leg, measured by real Blender.
            with open(os.path.join(out_dir, "round_1", "report.json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertTrue(first["ok"])
            self.assertEqual(first["dimensions"], [1.0, 1.0, 0.96])
            self.assertTrue(first["checks"]["on_ground"])
            self.assertTrue(first["checks"]["watertight"])
            self.assertFalse(first["checks"]["upright"])
            self.assertFalse(first["checks"]["connected"])
            layout = first["layout"]
            self.assertTrue(layout["support"]["evaluated"])
            self.assertTrue(layout["support"]["inverted_support"])
            self.assertEqual(len(layout["floating_parts"]), 1)
            floating = layout["floating_parts"][0]
            self.assertAlmostEqual(floating["gap"], 0.18, places=3)
            self.assertEqual(floating["direction"], "down")
            self.assertIn("down by 0.180 m", floating["move"])
            self.assertEqual(len(first["renders"]), 4)

            # Repair prompt carries the measured orientation and floating facts.
            text_requests = self._text_requests()
            self.assertEqual(len(text_requests), 3)
            repair_prompt = text_requests[1]["body"]["messages"][1]["content"]
            self.assertIn("inverted_support", repair_prompt)
            self.assertIn("UPSIDE DOWN", repair_prompt)
            self.assertIn("floating_part", repair_prompt)
            self.assertIn("down by 0.180 m", repair_prompt)

            # Round 2: fixed upright table passes geometry checks but the judge rejects it.
            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(all(second["checks"].values()), second["checks"])
            self.assertEqual(second["dimensions"], [1.0, 1.0, 0.78])
            self.assertFalse(second["layout"]["support"]["inverted_support"])
            self.assertEqual(second["layout"]["floating_parts"], [])
            self.assertEqual(len(second["renders"]), 4)
            with open(os.path.join(out_dir, "round_2", "judge.json"), encoding="utf-8") as handle:
                rejected = json.load(handle)
            self.assertFalse(rejected["matches"])
            self.assertEqual(rejected["score"], 4)

            # Judge feedback reaches the text model for the third script.
            judge_prompt = text_requests[2]["body"]["messages"][1]["content"]
            self.assertIn("vision judge", judge_prompt.lower())
            self.assertIn("legs look too thin", judge_prompt)
            self.assertIn("make the legs thicker", judge_prompt)
            self.assertIn("score 4/10", judge_prompt)

            # Round 3: thicker legs pass checks and the judge.
            with open(os.path.join(out_dir, "round_3", "report.json"), encoding="utf-8") as handle:
                third = json.load(handle)
            self.assertTrue(third["ok"])
            self.assertTrue(all(third["checks"].values()), third["checks"])
            self.assertEqual(third["dimensions"], [1.0, 1.0, 0.78])
            self.assertEqual(len(third["renders"]), 4)
            with open(os.path.join(out_dir, "round_3", "judge.json"), encoding="utf-8") as handle:
                accepted = json.load(handle)
            self.assertTrue(accepted["matches"])
            self.assertEqual(accepted["score"], 9)

            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["stop_reason"], "all checks passed and the vision judge agrees")
            self.assertEqual(len(history["rounds"]), 3)
            r1, r2, r3 = history["rounds"]
            self.assertFalse(r1["passed"])
            self.assertFalse(r1["checks"]["upright"])
            self.assertFalse(r1["checks"]["connected"])
            self.assertFalse(r2["passed"])
            self.assertTrue(all(r2["checks"].values()))
            self.assertEqual(r2["judge"]["score"], 4)
            self.assertTrue(r3["passed"])
            self.assertEqual(r3["judge"]["score"], 9)

            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_TABLE_THICK_LEGS_SCRIPT)

            # Both judge calls got 4 real PNGs; the last round's renders are real files.
            vision_requests = self._vision_requests()
            self.assertEqual(len(vision_requests), 2)
            for vision in vision_requests:
                user_content = vision["body"]["messages"][1]["content"]
                images = [part for part in user_content if part.get("type") == "image_url"]
                self.assertEqual(len(images), 4)
                for part in images:
                    url = part["image_url"]["url"]
                    self.assertTrue(url.startswith("data:image/png;base64,"))
                    self.assertEqual(base64.b64decode(url.split(",", 1)[1])[:8], b"\x89PNG\r\n\x1a\n")
            for path in third["renders"]:
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

    def test_loop_llm_repair_open_mesh_with_real_blender(self):
        self.server.text_replies = [
            "Here is the fixed script:\n```python\n" + FIXED_SCRIPT + "```\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            start_script = os.path.join(tmp, "open_box.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(OPEN_BROKEN_SCRIPT)
            out_dir = os.path.join(tmp, "llm-loop-out")
            env = dict(
                os.environ,
                BLENDER_BIN=BLENDER,
                BLENDER_AI_VISION_MODEL="",
                BLENDER_AI_VISION_URL="",
                BLENDER_AI_VISION_KEY="",
            )
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "loop.py"), start_script,
                    "--out", out_dir, "--fixer", "llm",
                    "--llm-url", self.llm_url, "--llm-model", "fake-text",
                    "--llm-key", "test-llm-key", "--max-rounds", "3",
                    "--res", "64", "--samples", "2", "--timeout", "180", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=300, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["stage"], "loop")
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["fixer"], "llm")
            self.assertEqual(summary["stop_reason"], "all checks passed")
            self.assertEqual(summary["rounds"], 2)
            self.assertEqual(summary["failed"], [])

            with open(os.path.join(out_dir, "round_1", "report.json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertTrue(first["ok"])
            self.assertIsNone(first["error"])
            self.assertTrue(first["checks"]["has_mesh"])
            self.assertFalse(first["checks"]["watertight"])
            self.assertGreater(first["boundary_edges"], 0)
            self.assertEqual(len(first["renders"]), 4)
            for path in first["renders"]:
                self.assertTrue(os.path.isfile(path))
                self.assertGreater(os.path.getsize(path), 0)
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(second["ok"])
            self.assertTrue(all(second["checks"].values()), second["checks"])
            self.assertTrue(second["checks"]["watertight"])
            self.assertEqual(len(second["renders"]), 4)
            for path in second["renders"]:
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["fixer"], "llm")
            self.assertEqual(history["stop_reason"], "all checks passed")
            self.assertEqual(len(history["rounds"]), 2)
            r1, r2 = history["rounds"]
            self.assertFalse(r1["passed"])
            self.assertFalse(r1["checks"]["watertight"])
            self.assertIn("LLM (fake-text) rewrote the script", r1["fix"])
            self.assertTrue(r2["passed"])
            with open(start_script, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), OPEN_BROKEN_SCRIPT)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_SCRIPT)

            requests = self._text_requests()
            self.assertEqual(len(requests), 1)
            self.assertEqual(self._vision_requests(), [])
            request = requests[0]
            self.assertTrue(request["path"].endswith("/chat/completions"))
            self.assertEqual(request["headers"].get("Authorization"), "Bearer test-llm-key")
            payload = request["body"]
            json.dumps(payload, allow_nan=False)
            self.assertEqual(payload["model"], "fake-text")
            self.assertTrue(math.isfinite(payload["temperature"]))
            self.assertIsInstance(payload["max_tokens"], int)
            self.assertGreater(payload["max_tokens"], 0)
            self.assertEqual([item["role"] for item in payload["messages"]], ["system", "user"])
            prompt = payload["messages"][1]["content"]
            self.assertIn("Current build script:", prompt)
            self.assertIn("import bmesh", prompt)
            self.assertIn("non-manifold", prompt)

    def test_loop_llm_retries_5xx_empty_answer_and_broken_json_with_real_blender(self):
        self.server.text_replies = [
            {"status": 429, "raw_body": '{"error": "slow down"}', "headers": {"Retry-After": "0"}},
            {"status": 503, "raw_body": '{"error": "busy"}'},
            {"reply": ""},
            {"status": 200, "raw_body": "not valid json"},
            "Here is the fixed script:\n```python\n" + FIXED_SCRIPT + "```\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            start_script = os.path.join(tmp, "open_box.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(OPEN_BROKEN_SCRIPT)
            out_dir = os.path.join(tmp, "retry-loop-out")
            env = dict(
                os.environ,
                BLENDER_BIN=BLENDER,
                BLENDER_AI_VISION_MODEL="",
                BLENDER_AI_VISION_URL="",
                BLENDER_AI_VISION_KEY="",
            )
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "loop.py"), start_script,
                    "--out", out_dir, "--fixer", "llm",
                    "--llm-url", self.llm_url, "--llm-model", "fake-text",
                    "--llm-key", "retry-key", "--max-rounds", "3",
                    "--res", "64", "--samples", "2", "--timeout", "180", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=360, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["stage"], "loop")
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["fixer"], "llm")
            self.assertEqual(summary["rounds"], 2)
            self.assertEqual(summary["failed"], [])

            requests = self._text_requests()
            self.assertEqual(len(requests), 5)
            self.assertEqual([item["status"] for item in requests], [429, 503, 200, 200, 200])
            for request in requests:
                json.dumps(request["body"], allow_nan=False)
                self.assertEqual(request["headers"].get("Authorization"), "Bearer retry-key")
                self.assertEqual(request["body"]["model"], "fake-text")
                self.assertIn("non-manifold", request["body"]["messages"][1]["content"])
            self.assertEqual(self._vision_requests(), [])

            with open(os.path.join(out_dir, "round_1", "report.json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertFalse(first["checks"]["watertight"])
            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(all(second["checks"].values()), second["checks"])
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(len(history["rounds"]), 2)
            self.assertIn("LLM (fake-text) rewrote the script", history["rounds"][0]["fix"])
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_SCRIPT)

    def test_loop_judge_retries_errors_and_rate_limit_with_real_blender(self):
        self.server.vision_replies = [
            {"status": 503, "raw_body": '{"error": "busy"}'},
            {"reply": ""},
            {"status": 200, "raw_body": "not valid json"},
            {"status": 429, "raw_body": '{"error": "slow"}', "headers": {"Retry-After": "0"}},
            GREEN_VERDICT,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            start_script = os.path.join(tmp, "cube.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(FIXED_SCRIPT)
            out_dir = os.path.join(tmp, "judge-retry-out")
            env = dict(
                os.environ,
                BLENDER_BIN=BLENDER,
                BLENDER_AI_VISION_MODEL="",
                BLENDER_AI_VISION_URL="",
                BLENDER_AI_VISION_KEY="",
            )
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "loop.py"), start_script,
                    "--out", out_dir, "--fixer", "rules", "--task", "a wooden cube",
                    "--judge-url", self.vision_url, "--judge-model", "fake-vision",
                    "--judge-key", "judge-key", "--min-score", "7",
                    "--max-rounds", "2", "--res", "64", "--samples", "2",
                    "--timeout", "180", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=360, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["stage"], "loop")
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["rounds"], 1)
            self.assertEqual(summary["failed"], [])

            requests = self._vision_requests()
            self.assertEqual(len(requests), 5)
            self.assertEqual([item["status"] for item in requests], [503, 200, 200, 429, 200])
            for request in requests:
                json.dumps(request["body"], allow_nan=False)
                self.assertTrue(request["path"].endswith("/vision/chat/completions"))
                self.assertEqual(request["headers"].get("Authorization"), "Bearer judge-key")
                payload = request["body"]
                self.assertEqual(payload["model"], "fake-vision")
                self.assertIn("Measured geometry facts", payload["messages"][0]["content"])
                images = [part for part in payload["messages"][1]["content"]
                          if isinstance(part, dict) and part.get("type") == "image_url"]
                self.assertEqual(len(images), 4)
                for part in images:
                    url = part["image_url"]["url"]
                    self.assertTrue(url.startswith("data:image/png;base64,"))
                    self.assertEqual(base64.b64decode(url.split(",", 1)[1])[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(self._text_requests(), [])

            with open(os.path.join(out_dir, "round_1", "judge.json"), encoding="utf-8") as handle:
                judged = json.load(handle)
            self.assertTrue(judged["matches"])
            self.assertEqual(judged["score"], 9)
            self.assertIsNone(judged["error"])
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["stop_reason"], "all checks passed and the vision judge agrees")
            self.assertEqual(len(history["rounds"]), 1)
            self.assertTrue(history["rounds"][0]["judge"]["matches"])
            self.assertEqual(history["rounds"][0]["judge"]["score"], 9)

    def test_from_text_json_with_judge_and_judge_cli_with_real_blender(self):
        self.server.text_replies = [
            "Here is the first script:\n```python\n" + BROKEN_SCRIPT + "```\n",
            "Here is the fixed script:\n```python\n" + FIXED_SCRIPT + "```\n",
        ]
        self.server.vision_replies = [GREEN_VERDICT]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "pipeline-out")
            env = dict(
                os.environ,
                BLENDER_BIN=BLENDER,
                BLENDER_AI_LLM_URL="",
                BLENDER_AI_LLM_MODEL="",
                BLENDER_AI_LLM_KEY="",
                BLENDER_AI_VISION_URL="",
                BLENDER_AI_VISION_MODEL="",
                BLENDER_AI_VISION_KEY="",
            )
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "from_text.py"), DESCRIPTION,
                    "--out", out_dir, "--max-rounds", "3",
                    "--res", "64", "--samples", "2", "--timeout", "180",
                    "--llm-url", self.llm_url, "--llm-model", "fake-text",
                    "--llm-key", "test-key",
                    "--judge-url", self.vision_url, "--judge-model", "fake-vision",
                    "--judge-key", "judge-key", "--min-score", "7", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=360, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["stage"], "from_text")
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["failed"], [])
            self.assertIsNone(summary["error"])
            self.assertEqual(summary["message"], "completed")
            self.assertEqual(summary["description"], DESCRIPTION)
            self.assertEqual(summary["model"], "fake-text")
            self.assertEqual(summary["judge_model"], "fake-vision")
            self.assertEqual(summary["loop_returncode"], 0)
            self.assertEqual(summary["start_script"], os.path.join(out_dir, "start.py"))
            self.assertIn("Vision judge: fake-vision", proc.stderr)
            self.assertIn("Round 1/", proc.stderr)
            self.assertIn("Result: PASS", proc.stderr)

            with open(os.path.join(out_dir, "request.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), DESCRIPTION + "\n")
            with open(os.path.join(out_dir, "start.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), BROKEN_SCRIPT)
            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["stop_reason"], "all checks passed and the vision judge agrees")
            self.assertEqual(len(history["rounds"]), 2)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), FIXED_SCRIPT)

            round_two = os.path.join(out_dir, "round_2")
            renders_dir = os.path.join(round_two, "renders")
            report_path = os.path.join(round_two, "report.json")
            with open(report_path, encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(second["ok"])
            self.assertTrue(all(second["checks"].values()), second["checks"])
            self.assertEqual(len(second["renders"]), 4)
            render_bytes = set()
            for path in second["renders"]:
                self.assertTrue(path.startswith(renders_dir))
                self.assertGreater(os.path.getsize(path), 0)
                with open(path, "rb") as handle:
                    raw = handle.read()
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertTrue(raw.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82"))
                render_bytes.add(raw)
            with open(os.path.join(round_two, "judge.json"), encoding="utf-8") as handle:
                judged = json.load(handle)
            self.assertTrue(judged["matches"])
            self.assertEqual(judged["score"], 9)

            judge_proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "judge.py"), DESCRIPTION, renders_dir,
                    "--url", self.vision_url, "--model", "fake-vision", "--key", "judge-key",
                    "--report", report_path, "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=180, env=env,
            )
            self.assertEqual(judge_proc.returncode, 0, judge_proc.stderr)
            judge_summary = json.loads(judge_proc.stdout)
            json.dumps(judge_summary, allow_nan=False)
            self.assertEqual(judge_summary["stage"], "judge")
            self.assertTrue(judge_summary["ok"])
            self.assertEqual(judge_summary["render_count"], 4)
            self.assertEqual(judge_summary["model"], "fake-vision")
            self.assertEqual(judge_summary["failed"], [])
            self.assertTrue(judge_summary["matches"])
            self.assertEqual(judge_summary["score"], 9)
            self.assertIsNone(judge_summary["error"])

            text_requests = self._text_requests()
            self.assertEqual(len(text_requests), 2)
            for request in text_requests:
                json.dumps(request["body"], allow_nan=False)
                self.assertEqual(request["headers"].get("Authorization"), "Bearer test-key")
                self.assertEqual(request["body"]["model"], "fake-text")
            self.assertIn("Current build script:", text_requests[1]["body"]["messages"][1]["content"])

            vision_requests = self._vision_requests()
            self.assertEqual(len(vision_requests), 2)
            for request in vision_requests:
                self.assertTrue(request["path"].endswith("/vision/chat/completions"))
                self.assertEqual(request["headers"].get("Authorization"), "Bearer judge-key")
                payload = request["body"]
                json.dumps(payload, allow_nan=False)
                self.assertEqual(payload["model"], "fake-vision")
                system = payload["messages"][0]["content"]
                self.assertIn("Measured geometry facts", system)
                self.assertIn("on_ground: yes", system)
                content = payload["messages"][1]["content"]
                self.assertIn(DESCRIPTION, content[0]["text"])
                images = [part for part in content if part.get("type") == "image_url"]
                self.assertEqual(len(images), 4)
                sent = set()
                for part in images:
                    url = part["image_url"]["url"]
                    self.assertTrue(url.startswith("data:image/png;base64,"))
                    raw = base64.b64decode(url.split(",", 1)[1])
                    self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                    sent.add(raw)
                self.assertEqual(sent, render_bytes)


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderLoopDiagnoseOnlyTests(unittest.TestCase):
    def test_loop_diagnose_only_json_with_real_blender(self):
        script = os.path.join(ROOT, "example_table.py")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "preflight-out")
            env = dict(os.environ, BLENDER_BIN=BLENDER)
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "loop.py"), script,
                    "--out", out_dir, "--diagnose-only", "--json",
                    "--res", "64", "--samples", "2", "--timeout", "180",
                ],
                capture_output=True, text=True, errors="replace", timeout=240, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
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


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderLoopRepairE2ETests(unittest.TestCase):
    def _env(self):
        return dict(os.environ, BLENDER_BIN=BLENDER)

    def test_loop_rules_repairs_floating_scene_with_real_blender(self):
        with tempfile.TemporaryDirectory() as tmp:
            start_script = os.path.join(tmp, "floating_cube.py")
            with open(start_script, "w", encoding="utf-8") as handle:
                handle.write(BROKEN_SCRIPT)
            out_dir = os.path.join(tmp, "loop-out")
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "loop.py"), start_script,
                    "--out", out_dir, "--fixer", "rules", "--max-rounds", "3",
                    "--res", "64", "--samples", "2", "--timeout", "180", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=300, env=self._env(),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["stage"], "loop")
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["fixer"], "rules")
            self.assertEqual(summary["stop_reason"], "all checks passed")
            self.assertEqual(summary["rounds"], 2)
            self.assertEqual(summary["failed"], [])
            self.assertEqual(summary["final_script"], os.path.join(out_dir, "final.py"))
            self.assertEqual(summary["history"], os.path.join(out_dir, "history.json"))

            with open(os.path.join(out_dir, "round_1", "report.json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertTrue(first["ok"])
            self.assertFalse(first["checks"]["on_ground"])
            self.assertAlmostEqual(first["layout"]["z_min"], 1.75, places=3)

            with open(os.path.join(out_dir, "round_2", "report.json"), encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertTrue(second["ok"])
            self.assertTrue(all(second["checks"].values()), second["checks"])
            self.assertAlmostEqual(second["layout"]["z_min"], 0.0, places=3)

            with open(os.path.join(out_dir, "history.json"), encoding="utf-8") as handle:
                history = json.load(handle)
            self.assertTrue(history["passed"])
            self.assertEqual(history["stop_reason"], "all checks passed")
            self.assertEqual(len(history["rounds"]), 2)
            r1, r2 = history["rounds"]
            self.assertFalse(r1["passed"])
            self.assertFalse(r1["checks"]["on_ground"])
            self.assertIn("ground", r1["fix"])
            self.assertTrue(r2["passed"])
            self.assertTrue(all(r2["checks"].values()))

            with open(start_script, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), BROKEN_SCRIPT)
            with open(os.path.join(out_dir, "final.py"), encoding="utf-8") as handle:
                final = handle.read()
            self.assertIn("auto-fix", final)
            self.assertIn("_o.location.z -= _min_z", final)
            with open(os.path.join(out_dir, "round_2", "build.py"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), final)

    def test_batch_preflight_json_over_all_examples_with_real_blender(self):
        pattern = os.path.join(ROOT, "example_*.py")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "batch_preflight.py"), pattern,
                    "--out", os.path.join(tmp, "preflight"), "--res", "64", "--samples", "2",
                    "--timeout", "180", "--jobs", "2", "--json",
                ],
                capture_output=True, text=True, errors="replace", timeout=360, env=self._env(),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            summary = json.loads(proc.stdout)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["stage"], "batch_preflight")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["count"], 6)
        self.assertEqual(summary["passed"], 6)
        self.assertEqual(summary["failed"], [])
        names = sorted(os.path.basename(item["script"]) for item in summary["scripts"])
        self.assertEqual(names, [
            "example_bookshelf.py", "example_chair.py", "example_lamp.py", "example_mug.py",
            "example_open_plate.py", "example_table.py",
        ])
        for item in summary["scripts"]:
            self.assertTrue(item["ok"], item)
            self.assertEqual(item["failed"], [])
            self.assertEqual(item["layout"]["floating_parts"], [])


if __name__ == "__main__":
    unittest.main()
