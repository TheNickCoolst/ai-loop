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
import os
import shutil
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

GREEN_VERDICT = json.dumps({
    "matches": True,
    "score": 9,
    "problems": [],
    "fix": "",
})


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.server.requests.append({"path": self.path, "body": body})
        if "vision" in self.path:
            queue = self.server.vision_replies
        else:
            queue = self.server.text_replies
        if not queue:
            reply = "{}"
        elif len(queue) == 1:
            reply = queue[0]
        else:
            reply = queue.pop(0)
        data = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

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


if __name__ == "__main__":
    unittest.main()
