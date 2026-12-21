"""Real Blender edge-case tests for blender_harness.py (skipped without Blender).

Covers an empty scene, an empty mesh object, multiple objects with a camera and
a light in the scene, loose vertices and a degenerate face, a build script that
raises, and an output path where the renders folder cannot be created.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HARNESS = os.path.join(ROOT, "blender_harness.py")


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

EMPTY_SCENE_SCRIPT = """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
"""

EMPTY_MESH_SCRIPT = """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new("EmptyMesh")
obj = bpy.data.objects.new("EmptyMesh", mesh)
bpy.context.collection.objects.link(obj)
"""

TWO_OBJECTS_CAMERA_LIGHT_SCRIPT = """import bmesh
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)

def box(name, cx):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.5)
    bmesh.ops.translate(bm, vec=(cx, 0.0, 0.25), verts=bm.verts[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

box("BoxA", 0.0)
box("BoxB", 0.5)

cam_data = bpy.data.cameras.new("ExtraCam")
cam = bpy.data.objects.new("ExtraCam", cam_data)
cam.location = (3.0, -3.0, 2.0)
bpy.context.collection.objects.link(cam)

light_data = bpy.data.lights.new("ExtraLight", "POINT")
light = bpy.data.objects.new("ExtraLight", light_data)
light.location = (1.0, 1.0, 2.0)
bpy.context.collection.objects.link(light)
"""

LOOSE_AND_DEGENERATE_SCRIPT = """import bmesh
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=0.5)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.25), verts=bm.verts[:])
# loose vertex inside the box
bm.verts.new((0.0, 0.0, 0.25))
# zero-area triangle (three collinear points) inside the box
v1 = bm.verts.new((0.0, 0.0, 0.3))
v2 = bm.verts.new((0.1, 0.0, 0.3))
v3 = bm.verts.new((0.2, 0.0, 0.3))
bm.faces.new((v1, v2, v3))
mesh = bpy.data.meshes.new("LooseMesh")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("LooseMesh", mesh)
bpy.context.collection.objects.link(obj)
"""

ERROR_SCRIPT = """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
raise RuntimeError("boom from build script")
"""

CUBE_SCRIPT = """import bmesh
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=0.5)
bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.25), verts=bm.verts[:])
mesh = bpy.data.meshes.new("Cube")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Cube", mesh)
bpy.context.collection.objects.link(obj)
"""


def _run_harness(script_text, tmp, prepare=None):
    script = os.path.join(tmp, "build.py")
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(script_text)
    out_dir = os.path.join(tmp, "out")
    os.makedirs(out_dir, exist_ok=True)
    if prepare:
        prepare(out_dir)
    proc = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python", HARNESS,
         "--", script, out_dir, "64", "2"],
        capture_output=True, text=True, errors="replace", timeout=240,
    )
    report_path = os.path.join(out_dir, "report.json")
    report = None
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
    return proc, report, out_dir


@unittest.skipUnless(BLENDER, "Blender binary not found")
class RealBlenderHarnessEdgeTests(unittest.TestCase):
    def test_empty_scene_reports_no_mesh_and_no_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, report, out_dir = _run_harness(EMPTY_SCENE_SCRIPT, tmp)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertTrue(report["ok"])
            self.assertIsNone(report["error"])
            self.assertEqual(report["objects"], [])
            self.assertEqual(report["renders"], [])
            self.assertIsNone(report["error_stage"])
            self.assertIsNone(report["error_type"])
            self.assertEqual(report["checks"]["has_mesh"], False)
            self.assertEqual(report["checks"]["watertight"], False)
            self.assertEqual(report["checks"]["on_ground"], False)
            self.assertTrue(any("no mesh objects" in w for w in report["warnings"]))
            self.assertFalse(os.path.exists(os.path.join(out_dir, "renders")))

    def test_empty_mesh_object_is_not_watertight(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, report, _ = _run_harness(EMPTY_MESH_SCRIPT, tmp)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertTrue(report["ok"])
            self.assertEqual(report["objects"], ["EmptyMesh"])
            self.assertEqual(report["vertices"], 0)
            self.assertEqual(report["faces"], 0)
            self.assertFalse(report["checks"]["has_mesh"] and report["checks"]["watertight"])
            self.assertTrue(report["checks"]["has_mesh"])
            self.assertFalse(report["checks"]["watertight"])
            self.assertTrue(any("no faces" in w for w in report["warnings"]))

    def test_multiple_meshes_with_camera_and_light(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, report, _ = _run_harness(TWO_OBJECTS_CAMERA_LIGHT_SCRIPT, tmp)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertTrue(report["ok"])
            self.assertIsNone(report["error"])
            self.assertEqual(sorted(report["objects"]), ["BoxA", "BoxB"])
            self.assertNotIn("ExtraCam", report["objects"])
            self.assertNotIn("ExtraLight", report["objects"])
            self.assertEqual(report["loose_parts"], 2)
            self.assertEqual(report["non_manifold_edges"], 0)
            self.assertTrue(all(report["checks"].values()), report["checks"])
            self.assertEqual(len(report["renders"]), 4)
            for path in report["renders"]:
                self.assertTrue(os.path.getsize(path) > 0)

    def test_loose_vertex_and_degenerate_face_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, report, _ = _run_harness(LOOSE_AND_DEGENERATE_SCRIPT, tmp)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertTrue(report["ok"])
            self.assertEqual(report["loose_vertices"], 1)
            self.assertEqual(report["degenerate_faces"], 1)
            self.assertFalse(report["checks"]["no_loose_vertices"])
            self.assertTrue(any("loose vertices" in w for w in report["warnings"]))
            self.assertTrue(any("degenerate faces" in w for w in report["warnings"]))

    def test_build_script_error_is_reported_without_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, report, _ = _run_harness(ERROR_SCRIPT, tmp)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertFalse(report["ok"])
            self.assertIn("RuntimeError: boom from build script", report["error"])
            self.assertEqual(report["error_stage"], "build")
            self.assertEqual(report["error_type"], "RuntimeError")
            self.assertEqual(report["renders"], [])
            self.assertEqual(report["checks"], {})

    def test_blocked_render_path_fails_with_error_but_keeps_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            def block_renders(out_dir):
                with open(os.path.join(out_dir, "renders"), "w", encoding="utf-8") as handle:
                    handle.write("not a folder")

            proc, report, _ = _run_harness(CUBE_SCRIPT, tmp, prepare=block_renders)
            self.assertTrue(report is not None, proc.stdout + proc.stderr)
            self.assertFalse(report["ok"])
            self.assertIsNotNone(report["error"])
            self.assertIn("renders", report["error"])
            self.assertEqual(report["error_stage"], "render")
            self.assertEqual(report["error_type"], "FileExistsError")
            self.assertEqual(report["renders"], [])
            # the mesh analysis ran before the render step failed
            self.assertTrue(all(report["checks"].values()), report["checks"])


if __name__ == "__main__":
    unittest.main()
