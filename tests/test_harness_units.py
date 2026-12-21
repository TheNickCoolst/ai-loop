"""Offline unit tests for blender_harness.py error handling with fake bpy modules.

These tests need no Blender: bpy, bmesh and mathutils are replaced by small
fakes, so the setup helpers and the staged error report can be checked fast.
"""

import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

VALID_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17
             + b"\x00\x00\x00\x00IEND\xaeB`\x82")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class FakeVector:
    def __init__(self, value=(0.0, 0.0, 0.0)):
        if isinstance(value, FakeVector):
            self.x, self.y, self.z = value.x, value.y, value.z
        else:
            self.x, self.y, self.z = (float(part) for part in value)

    def __add__(self, other):
        return FakeVector((self.x + other.x, self.y + other.y, self.z + other.z))

    def __sub__(self, other):
        return FakeVector((self.x - other.x, self.y - other.y, self.z - other.z))

    def __mul__(self, scalar):
        return FakeVector((self.x * scalar, self.y * scalar, self.z * scalar))

    @property
    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)

    def __getitem__(self, index):
        return (self.x, self.y, self.z)[index]

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def to_track_quat(self, *args):
        return types.SimpleNamespace(to_euler=lambda: (0.0, 0.0, 0.0))


class FakeSocket:
    def __init__(self):
        self.default_value = None


class WorldOk:
    def __init__(self):
        self.use_nodes = False
        self.color = None
        self.sockets = {"Color": FakeSocket(), "Strength": FakeSocket()}
        background = types.SimpleNamespace(inputs=self.sockets)
        self.node_tree = types.SimpleNamespace(nodes=types.SimpleNamespace(get=lambda name: background))


class WorldFail:
    def __init__(self):
        self.use_nodes = False
        self.color = None

    @property
    def node_tree(self):
        raise AttributeError("node_tree is not available")


class EeveeFail:
    @property
    def taa_render_samples(self):
        return 16

    @taa_render_samples.setter
    def taa_render_samples(self, value):
        raise AttributeError("taa_render_samples is read-only")


class RenderSettings:
    def __init__(self, allowed_engines):
        self.allowed_engines = set(allowed_engines)
        self._engine = "INIT"
        self.resolution_x = 0
        self.resolution_y = 0
        self.resolution_percentage = 0
        self.film_transparent = False
        self.image_settings = types.SimpleNamespace(file_format=None, color_mode=None)
        self.filepath = ""

    @property
    def engine(self):
        return self._engine

    @engine.setter
    def engine(self, value):
        if value not in self.allowed_engines:
            raise TypeError(f"enum {value!r} not found")
        self._engine = value


class Scene:
    def __init__(self, allowed_engines=("BLENDER_EEVEE",), eevee=None):
        self.render = RenderSettings(allowed_engines)
        self.eevee = eevee if eevee is not None else types.SimpleNamespace(taa_render_samples=16)
        self.cycles = types.SimpleNamespace(samples=0, device="")
        self.collection = types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda obj: None))
        self.world = None
        self.camera = None


class FakeObject:
    def __init__(self, name, data):
        self.name = name
        self.data = data
        self.location = FakeVector()
        self.rotation_euler = None


class FakeBpy:
    def __init__(self, scene, worlds_factory=WorldOk, save_error=None):
        self.scene = scene
        self.save_error = save_error
        self.saved = []
        self.context = types.SimpleNamespace(scene=scene)
        self.data = types.SimpleNamespace(
            worlds=types.SimpleNamespace(new=lambda name: worlds_factory()),
            lights=types.SimpleNamespace(new=lambda name, kind: types.SimpleNamespace(energy=0)),
            objects=types.SimpleNamespace(new=lambda name, data: FakeObject(name, data)),
            cameras=types.SimpleNamespace(
                new=lambda name: types.SimpleNamespace(lens=0.0, sensor_width=0.0, clip_start=0.0, clip_end=0.0)
            ),
        )
        self.ops = types.SimpleNamespace(
            wm=types.SimpleNamespace(
                read_factory_settings=self._read_factory_settings,
                save_as_mainfile=self._save_as_mainfile,
            ),
            render=types.SimpleNamespace(render=self._render),
        )

    def _read_factory_settings(self, **kwargs):
        return None

    def _save_as_mainfile(self, filepath=None):
        if self.save_error is not None:
            raise self.save_error
        self.saved.append(filepath)
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write("fake blend")

    def _render(self, write_still=False):
        path = self.scene.render.filepath
        with open(path, "wb") as handle:
            handle.write(VALID_PNG)


class FakeMatrix:
    def __matmul__(self, vector):
        return FakeVector((vector.x, vector.y, vector.z))


class FakeBMVert:
    def __init__(self, index, co):
        self.index = index
        self.co = co
        self.link_edges = []


class FakeFace:
    def __init__(self, area):
        self.verts = [1, 2, 3]
        self._area = area

    def calc_area(self):
        return self._area


class FakeBM:
    def __init__(self):
        self.verts = []
        self.edges = []
        self.faces = []

    def from_mesh(self, mesh):
        self.verts = list(mesh._verts)
        self.edges = list(mesh._edges)
        self.faces = list(mesh._faces)

    def free(self):
        return None


class FakeMeshObject:
    def __init__(self, name, coords, face_areas=()):
        self.name = name
        self.type = "MESH"
        self.material_slots = []
        self.data = types.SimpleNamespace(materials=[])
        self.matrix_world = FakeMatrix()
        self._verts = [FakeBMVert(index, FakeVector(co)) for index, co in enumerate(coords)]
        self._edges = []
        self._faces = [FakeFace(area) for area in face_areas]

    def evaluated_get(self, depsgraph):
        return self

    def to_mesh(self):
        return types.SimpleNamespace(_verts=self._verts, _edges=self._edges, _faces=self._faces)

    def to_mesh_clear(self):
        return None


def _load_harness(fake_bpy):
    bpy_mod = types.ModuleType("bpy")
    bpy_mod.context = fake_bpy.context
    bpy_mod.data = fake_bpy.data
    bpy_mod.ops = fake_bpy.ops
    bmesh_mod = types.ModuleType("bmesh")
    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Vector = FakeVector
    with mock.patch.dict(sys.modules, {"bpy": bpy_mod, "bmesh": bmesh_mod, "mathutils": mathutils_mod}):
        spec = importlib.util.spec_from_file_location("ai_harness_units", os.path.join(ROOT, "blender_harness.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class SetupHelperTests(unittest.TestCase):
    def test_setup_world_uses_nodes_when_available(self):
        scene = Scene()
        module = _load_harness(FakeBpy(scene))
        self.assertIsNone(module._setup_world())
        self.assertTrue(scene.world.use_nodes)
        self.assertEqual(scene.world.sockets["Color"].default_value, (0.22, 0.23, 0.26, 1.0))
        self.assertEqual(scene.world.sockets["Strength"].default_value, 0.7)
        self.assertIsNone(scene.world.color)

    def test_setup_world_falls_back_and_returns_warning(self):
        scene = Scene()
        module = _load_harness(FakeBpy(scene, worlds_factory=WorldFail))
        note = module._setup_world()
        self.assertIn("world node setup failed", note)
        self.assertIn("AttributeError", note)
        self.assertEqual(scene.world.color, (0.22, 0.23, 0.26))

    def test_select_engine_tries_candidates_until_supported(self):
        scene = Scene(allowed_engines=("CYCLES",))
        module = _load_harness(FakeBpy(scene))
        self.assertIsNone(module._select_engine(scene))
        self.assertEqual(scene.render.engine, "CYCLES")

    def test_select_engine_warns_when_none_supported(self):
        scene = Scene(allowed_engines=())
        module = _load_harness(FakeBpy(scene))
        note = module._select_engine(scene)
        self.assertIn("no supported render engine found", note)
        self.assertEqual(scene.render.engine, "INIT")

    def test_set_samples_eevee_and_failure_warning(self):
        scene = Scene(eevee=types.SimpleNamespace(taa_render_samples=16))
        module = _load_harness(FakeBpy(scene))
        scene.render.engine = "BLENDER_EEVEE"
        self.assertIsNone(module._set_samples(scene, 4))
        self.assertEqual(scene.eevee.taa_render_samples, 4)

        failing = Scene(eevee=EeveeFail())
        module2 = _load_harness(FakeBpy(failing))
        failing.render.engine = "BLENDER_EEVEE"
        note = module2._set_samples(failing, 4)
        self.assertIn("could not set EEVEE render samples", note)
        self.assertIn("AttributeError", note)

    def test_set_samples_cycles_sets_cpu_samples(self):
        scene = Scene(allowed_engines=("CYCLES",))
        module = _load_harness(FakeBpy(scene))
        scene.render.engine = "CYCLES"
        self.assertIsNone(module._set_samples(scene, 8))
        self.assertEqual(scene.cycles.samples, 8)
        self.assertEqual(scene.cycles.device, "CPU")

    def test_set_samples_unknown_engine_is_noop(self):
        scene = Scene(allowed_engines=())
        module = _load_harness(FakeBpy(scene))
        self.assertIsNone(module._set_samples(scene, 8))
        self.assertEqual(scene.cycles.samples, 0)


class RenderViewsTests(unittest.TestCase):
    def test_render_views_renders_four_views_and_collects_setup_warnings(self):
        scene = Scene(allowed_engines=("BLENDER_EEVEE",), eevee=EeveeFail())
        module = _load_harness(FakeBpy(scene, worlds_factory=WorldFail))
        stats = {"bbox_min": [0.0, 0.0, 0.0], "bbox_max": [1.0, 1.0, 1.0], "warnings": ["existing"]}
        with tempfile.TemporaryDirectory() as tmp:
            rendered = module.render_views(tmp, 64, 2, stats)
            self.assertEqual(len(rendered), 4)
            names = sorted(os.path.basename(path) for path in rendered)
            self.assertEqual(names, ["back.png", "front.png", "iso.png", "right.png"])
            for path in rendered:
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), VALID_PNG)
        self.assertEqual(stats["warnings"][0], "existing")
        self.assertTrue(any("world node setup failed" in note for note in stats["warnings"]))
        self.assertTrue(any("could not set EEVEE render samples" in note for note in stats["warnings"]))
        self.assertEqual(len(stats["warnings"]), 3)

    def test_render_views_warns_when_no_engine_is_supported(self):
        scene = Scene(allowed_engines=())
        module = _load_harness(FakeBpy(scene))
        stats = {"bbox_min": [0.0, 0.0, 0.0], "bbox_max": [1.0, 1.0, 1.0], "warnings": []}
        with tempfile.TemporaryDirectory() as tmp:
            rendered = module.render_views(tmp, 64, 2, stats)
        self.assertEqual(len(rendered), 4)
        self.assertTrue(any("no supported render engine found" in note for note in stats["warnings"]))

    def test_render_views_handles_non_finite_bbox_and_bad_resolution(self):
        scene = Scene(allowed_engines=("BLENDER_EEVEE",))
        module = _load_harness(FakeBpy(scene))
        stats = {
            "bbox_min": [float("nan"), 0.0, 0.0],
            "bbox_max": [float("inf"), 1.0, 1.0],
            "warnings": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            rendered = module.render_views(tmp, 0, -4, stats)
        self.assertEqual(len(rendered), 4)
        self.assertEqual(scene.render.resolution_x, 512)
        self.assertTrue(math.isfinite(scene.camera.data.clip_start))
        self.assertTrue(math.isfinite(scene.camera.data.clip_end))

    def test_normalized_positive_int_rejects_bad_values(self):
        module = _load_harness(FakeBpy(Scene()))
        for value in (True, False, None, 0, -4, 1.5, float("nan"), "bad"):
            with self.subTest(value=value):
                self.assertEqual(module._normalized_positive_int(value, 16), 16)
        self.assertEqual(module._normalized_positive_int(2.0, 16), 2)
        self.assertEqual(module._normalized_positive_int("64", 16), 64)

    def test_render_views_warns_when_render_writes_nothing_or_empty_file(self):
        for mode in ("missing", "empty"):
            with self.subTest(mode=mode):
                scene = Scene(allowed_engines=("BLENDER_EEVEE",))
                module = _load_harness(FakeBpy(scene))
                if mode == "missing":
                    module.bpy.ops.render.render = lambda write_still=False: None
                else:
                    def write_empty(write_still=False):
                        with open(scene.render.filepath, "wb"):
                            pass
                    module.bpy.ops.render.render = write_empty
                stats = {"bbox_min": [0.0, 0.0, 0.0], "bbox_max": [1.0, 1.0, 1.0], "warnings": []}
                with tempfile.TemporaryDirectory() as tmp:
                    rendered = module.render_views(tmp, 64, 2, stats)
                self.assertEqual(rendered, [])
                self.assertTrue(any("render did not write a file" in note for note in stats["warnings"]))

    def test_render_views_rejects_truncated_png_and_removes_it(self):
        scene = Scene(allowed_engines=("BLENDER_EEVEE",))
        module = _load_harness(FakeBpy(scene))

        def write_partial(write_still=False):
            with open(scene.render.filepath, "wb") as handle:
                handle.write(VALID_PNG[:24])

        module.bpy.ops.render.render = write_partial
        stats = {"bbox_min": [0.0, 0.0, 0.0], "bbox_max": [1.0, 1.0, 1.0], "warnings": []}
        with tempfile.TemporaryDirectory() as tmp:
            rendered = module.render_views(tmp, 64, 2, stats)
            leftovers = [name for name in os.listdir(tmp) if name.endswith(".png")]
        self.assertEqual(rendered, [])
        self.assertEqual(leftovers, [])
        self.assertTrue(any("damaged or truncated" in note for note in stats["warnings"]))


class AnalyzeSceneTests(unittest.TestCase):
    def _module(self, objects):
        scene = Scene()
        scene.objects = objects
        fake_bpy = FakeBpy(scene)
        fake_bpy.context.evaluated_depsgraph_get = lambda: None
        module = _load_harness(fake_bpy)
        module.bmesh = types.SimpleNamespace(new=FakeBM)
        return module

    def test_non_finite_vertices_are_ignored_and_report_stays_strict_json(self):
        obj = FakeMeshObject("Chaos", [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
            (float("nan"), 0.0, 0.0), (float("inf"), 0.0, 0.0),
        ], face_areas=[0.5, float("nan")])
        module = self._module([obj])
        report = module.analyze_scene()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["objects"], ["Chaos"])
        self.assertTrue(any("non-finite" in warning for warning in report["warnings"]))
        self.assertEqual(report["degenerate_faces"], 1)
        self.assertTrue(all(math.isfinite(value) for value in report["dimensions"]))
        self.assertTrue(all(math.isfinite(value) for value in report["bbox_min"]))
        self.assertTrue(all(math.isfinite(value) for value in report["bbox_max"]))

    def test_all_non_finite_vertices_still_return_finite_bounds(self):
        obj = FakeMeshObject("Emptyish", [
            (float("nan"), float("nan"), float("nan")),
            (float("inf"), float("-inf"), float("nan")),
        ], face_areas=[0.0])
        module = self._module([obj])
        report = module.analyze_scene()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["bbox_min"], [0.0, 0.0, 0.0])
        self.assertEqual(report["bbox_max"], [0.0, 0.0, 0.0])
        self.assertEqual(report["dimensions"], [0.0, 0.0, 0.0])


class ParseArgsTests(unittest.TestCase):
    def _parse(self, argv):
        module = _load_harness(FakeBpy(Scene()))
        with mock.patch.object(sys, "argv", ["blender", "--python", "blender_harness.py", "--", *argv]):
            return module.parse_args()

    def test_valid_args_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "build.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("x = 1\n")
            out = os.path.join(tmp, "out")
            script_path, out_path, resolution, samples = self._parse([script, out, "64", "2"])
            self.assertEqual(script_path, os.path.abspath(script))
            self.assertEqual(out_path, os.path.abspath(out))
            self.assertEqual((resolution, samples), (64, 2))
            defaults = self._parse([script, out])
            self.assertEqual(defaults[2:], (512, 16))

    def test_missing_or_invalid_args_exit_with_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "build.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("x = 1\n")
            out = os.path.join(tmp, "out")
            file_out = os.path.join(tmp, "file-out")
            with open(file_out, "w", encoding="utf-8") as handle:
                handle.write("x")
            cases = [
                ([], "usage"),
                ([script], "usage"),
                ([os.path.join(tmp, "missing.py"), out], "build script not found"),
                ([script, file_out], "not a directory"),
                ([script, out, "0"], "resolution"),
                ([script, out, "abc"], "resolution"),
                ([script, out, "1.5"], "resolution"),
                ([script, out, "64", "0"], "samples"),
                ([script, out, "64", "bad"], "samples"),
            ]
            for argv, expected in cases:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        self._parse(argv)
                    self.assertIn(expected, str(ctx.exception))

    def test_parse_positive_int_rejects_bool_and_non_numeric_directly(self):
        module = _load_harness(FakeBpy(Scene()))
        for raw in (True, False, None, "1.5", 0, -3):
            with self.subTest(raw=raw):
                with self.assertRaises(SystemExit) as ctx:
                    module._parse_positive_int(raw, "resolution")
                self.assertIn("resolution", str(ctx.exception))


class MainStageTests(unittest.TestCase):
    def _run_main(self, script_text, fake_bpy, patch_target=None, patch_kwargs=None):
        module = _load_harness(fake_bpy)
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "build.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(script_text)
            out_dir = os.path.join(tmp, "out")
            argv = ["blender", "--background", "--python", "blender_harness.py",
                    "--", script, out_dir, "64", "2"]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                if patch_target is None:
                    module.main()
                else:
                    with mock.patch.object(module, patch_target, **(patch_kwargs or {})):
                        module.main()
            with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as handle:
                report = json.load(handle)
        return report

    def test_success_report_has_no_error_stage(self):
        scene = Scene()
        report = self._run_main("x = 1\n", FakeBpy(scene), "analyze_scene",
                                {"return_value": {"objects": [], "checks": {}, "warnings": []}})
        self.assertTrue(report["ok"])
        self.assertIsNone(report["error"])
        self.assertIsNone(report["error_stage"])
        self.assertIsNone(report["error_type"])

    def test_build_error_sets_build_stage_and_type(self):
        report = self._run_main("raise RuntimeError('boom from script')\n", FakeBpy(Scene()))
        self.assertFalse(report["ok"])
        self.assertIn("RuntimeError: boom from script", report["error"])
        self.assertEqual(report["error_stage"], "build")
        self.assertEqual(report["error_type"], "RuntimeError")

    def test_analyze_error_sets_analyze_stage(self):
        report = self._run_main("x = 1\n", FakeBpy(Scene()), "analyze_scene",
                                {"side_effect": ValueError("bad mesh")})
        self.assertFalse(report["ok"])
        self.assertEqual(report["error_stage"], "analyze")
        self.assertEqual(report["error_type"], "ValueError")
        self.assertIn("ValueError: bad mesh", report["error"])

    def test_render_error_sets_render_stage(self):
        scene = Scene()
        analysis = {"objects": ["Box"], "checks": {}, "warnings": [], "bbox_min": [0, 0, 0], "bbox_max": [1, 1, 1]}
        module = _load_harness(FakeBpy(scene))
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "build.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("x = 1\n")
            out_dir = os.path.join(tmp, "out")
            argv = ["blender", "--background", "--python", "blender_harness.py",
                    "--", script, out_dir, "64", "2"]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    mock.patch.object(module, "analyze_scene", return_value=analysis), \
                    mock.patch.object(module, "render_views", side_effect=RuntimeError("render broke")):
                module.main()
            with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as handle:
                report = json.load(handle)
        self.assertFalse(report["ok"])
        self.assertEqual(report["error_stage"], "render")
        self.assertEqual(report["error_type"], "RuntimeError")
        self.assertIn("render broke", report["error"])

    def test_save_error_sets_save_stage(self):
        report = self._run_main(
            "x = 1\n", FakeBpy(Scene(), save_error=OSError("disk full")),
            "analyze_scene", {"return_value": {"objects": [], "checks": {}, "warnings": []}},
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["error_stage"], "save")
        self.assertEqual(report["error_type"], "OSError")
        self.assertIn("disk full", report["error"])


if __name__ == "__main__":
    unittest.main()
