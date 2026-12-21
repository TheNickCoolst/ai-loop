"""Run inside Blender (headless): execute a build script, check the mesh, render views.

Usage (normally started by run.py):
  blender --background --factory-startup --python blender_harness.py -- \
      BUILD_SCRIPT OUT_DIR [RES] [SAMPLES]

The build script runs in an empty scene and must create its objects there.
This harness then checks watertightness, sizes and loose parts, renders
several views to OUT_DIR/renders, saves OUT_DIR/scene.blend and writes
OUT_DIR/report.json (also printed between JSON markers).
"""

import json
import math
import os
import runpy
import sys
import time
import traceback

import bmesh
import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cli_util  # noqa: E402
import geometry_diag  # noqa: E402

_json_safe = cli_util._json_safe
MARK_BEGIN = "===BLENDER_AI_REPORT_BEGIN==="
MARK_END = "===BLENDER_AI_REPORT_END==="


def analyze_scene():
    """Mesh checks over all visible mesh objects, modifiers included."""
    scene = bpy.context.scene
    objs = [o for o in scene.objects if o.type == "MESH"]
    depsgraph = bpy.context.evaluated_depsgraph_get()

    total_verts = total_faces = total_tris = 0
    non_manifold_edges = boundary_edges = loose_verts = degenerate_faces = 0
    loose_parts = 0
    materials = set()
    bb_min = Vector((1e18, 1e18, 1e18))
    bb_max = Vector((-1e18, -1e18, -1e18))
    names = []
    seen_co = False
    non_finite_vertices = 0
    shells = []

    for obj in objs:
        names.append(obj.name)
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            total_verts += len(bm.verts)
            total_faces += len(bm.faces)
            total_tris += sum(max(0, len(f.verts) - 2) for f in bm.faces)
            mw = evaluated.matrix_world

            non_manifold_edges += sum(1 for e in bm.edges if not e.is_manifold)
            boundary_edges += sum(1 for e in bm.edges if e.is_boundary)
            loose_verts += sum(1 for v in bm.verts if not v.link_edges)
            for face in bm.faces:
                area = cli_util._finite_number(face.calc_area())
                if area is None or area < 1e-10:
                    degenerate_faces += 1

            # Count separate shells (connected components of vertices) and
            # record the world-space bounding box of each shell.
            visited = set()
            for v in bm.verts:
                if v.index in visited:
                    continue
                stack = [v]
                visited.add(v.index)
                part_size = 0
                part_min = [None, None, None]
                part_max = [None, None, None]
                while stack:
                    cur = stack.pop()
                    part_size += 1
                    w = mw @ cur.co
                    coords = [cli_util._finite_number(w[axis]) for axis in range(3)]
                    if all(value is not None for value in coords):
                        for axis, value in enumerate(coords):
                            if part_min[axis] is None or value < part_min[axis]:
                                part_min[axis] = value
                            if part_max[axis] is None or value > part_max[axis]:
                                part_max[axis] = value
                    for e in cur.link_edges:
                        other = e.other_vert(cur)
                        if other.index not in visited:
                            visited.add(other.index)
                            stack.append(other)
                if part_size > 0:
                    if part_min[0] is None:
                        part_min = [0.0, 0.0, 0.0]
                        part_max = [0.0, 0.0, 0.0]
                    shells.append({
                        "name": f"{obj.name}.{loose_parts}",
                        "bbox_min": part_min,
                        "bbox_max": part_max,
                    })
                    loose_parts += 1

            for v in bm.verts:
                w = mw @ v.co
                coords = [cli_util._finite_number(w[axis]) for axis in range(3)]
                if any(value is None for value in coords):
                    non_finite_vertices += 1
                    continue
                bb_min.x = min(bb_min.x, coords[0]); bb_min.y = min(bb_min.y, coords[1]); bb_min.z = min(bb_min.z, coords[2])
                bb_max.x = max(bb_max.x, coords[0]); bb_max.y = max(bb_max.y, coords[1]); bb_max.z = max(bb_max.z, coords[2])
                seen_co = True
            bm.free()
        finally:
            evaluated.to_mesh_clear()

        for slot in obj.material_slots:
            if slot.material is not None:
                materials.add(slot.material.name)
        for mat in getattr(obj.data, "materials", []):
            if mat is not None:
                materials.add(mat.name)

    if seen_co:
        size = bb_max - bb_min
    else:
        bb_min = bb_max = size = Vector((0.0, 0.0, 0.0))
    size_values = [cli_util.finite_number(size[axis], 0.0) for axis in range(3)]
    bb_min_values = [cli_util.finite_number(bb_min[axis], 0.0) for axis in range(3)]
    bb_max_values = [cli_util.finite_number(bb_max[axis], 0.0) for axis in range(3)]

    layout = geometry_diag.diagnose(Vector(bb_min_values), Vector(bb_max_values), shells)

    warnings = []
    if not objs:
        warnings.append("build script created no mesh objects")
    elif total_faces == 0:
        warnings.append("mesh objects have no faces (empty mesh)")
    if non_manifold_edges > 0:
        warnings.append(f"{non_manifold_edges} non-manifold edges: mesh has holes or broken faces")
    if loose_verts > 0:
        warnings.append(f"{loose_verts} loose vertices")
    if degenerate_faces > 0:
        warnings.append(f"{degenerate_faces} degenerate faces (zero area)")
    if non_finite_vertices > 0:
        warnings.append(f"{non_finite_vertices} vertices with non-finite coordinates were ignored")
    max_dim = max(size_values) if objs else 0.0
    if objs and max_dim < 0.01:
        warnings.append("model is very small (< 0.01 m)")
    if max_dim > 100.0:
        warnings.append("model is very large (> 100 m)")
    if loose_parts > len(objs) and len(objs) > 0:
        warnings.append(f"model has {loose_parts} separate shells for {len(objs)} objects")
    if objs:
        warnings += geometry_diag.layout_warnings(layout)

    support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
    checks = {
        "has_mesh": bool(objs),
        "watertight": bool(objs) and total_faces > 0 and non_manifold_edges == 0,
        "no_loose_vertices": loose_verts == 0,
        "on_ground": bool(objs) and bool(layout.get("on_ground")),
        "upright": bool(objs) and not bool(support.get("inverted_support")),
        "connected": bool(objs) and not layout.get("floating_parts"),
    }
    return {
        "objects": names,
        "materials": len(materials),
        "vertices": total_verts,
        "faces": total_faces,
        "triangles": total_tris,
        "loose_parts": loose_parts,
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "loose_vertices": loose_verts,
        "degenerate_faces": degenerate_faces,
        "bbox_min": [round(value, 4) for value in bb_min_values],
        "bbox_max": [round(value, 4) for value in bb_max_values],
        "dimensions": [round(value, 4) for value in size_values],
        "layout": layout,
        "checks": checks,
        "warnings": warnings,
    }


def _setup_world():
    """Set up the render world. Returns a warning text when node setup failed."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("HarnessWorld")
    scene.world = world
    try:
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0.22, 0.23, 0.26, 1.0)
            bg.inputs["Strength"].default_value = 0.7
            return None
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        world.color = (0.22, 0.23, 0.26)
        return f"world node setup failed ({type(exc).__name__}: {exc}); using flat world color"
    world.color = (0.22, 0.23, 0.26)
    return None


def _select_engine(scene):
    """Pick a render engine Blender supports. Returns a warning text or None."""
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
        try:
            scene.render.engine = engine
            return None
        except TypeError:
            continue
    return f"no supported render engine found; using {scene.render.engine}"


def _set_samples(scene, samples):
    """Set render samples for the active engine. Returns a warning text or None."""
    if scene.render.engine.startswith("BLENDER_EEVEE"):
        try:
            scene.eevee.taa_render_samples = samples
        except (AttributeError, TypeError, ValueError) as exc:
            return f"could not set EEVEE render samples ({type(exc).__name__}: {exc})"
    elif scene.render.engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.device = "CPU"
    return None


def _add_sun(name, energy, rot_deg):
    data = bpy.data.lights.new(name, "SUN")
    data.energy = energy
    obj = bpy.data.objects.new(name, data)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.context.scene.collection.objects.link(obj)


def _normalized_positive_int(value, default):
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value if value > 0 else default
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value <= 0:
            return default
        return int(value)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if number > 0 else default


def _bbox_point(stats, key):
    raw = stats.get(key) if isinstance(stats, dict) else None
    if isinstance(raw, (list, tuple)):
        values = list(raw[:3]) + [0.0] * (3 - min(len(raw), 3))
    else:
        values = [0.0, 0.0, 0.0]
    return Vector([cli_util.finite_number(value, 0.0) for value in values[:3]])


def _render_problem(path):
    try:
        size = os.path.getsize(path) if os.path.isfile(path) else 0
    except OSError:
        size = 0
    if size <= 0:
        return f"render did not write a file: {path}"
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        return f"could not read render {path}: {exc}"
    problem = cli_util.png_problem(raw)
    if problem == "not a PNG":
        return f"render file is not a PNG: {path}"
    if problem:
        return f"render PNG is damaged or truncated: {path}"
    return None


def render_views(out_dir, resolution, samples, stats):
    scene = bpy.context.scene
    if not isinstance(stats, dict):
        stats = {}
    resolution = _normalized_positive_int(resolution, 512)
    samples = _normalized_positive_int(samples, 16)
    os.makedirs(out_dir, exist_ok=True)

    notes = []
    world_note = _setup_world()
    if world_note:
        notes.append(world_note)
    _add_sun("HarnessKey", 3.0, (50.0, 0.0, 35.0))
    _add_sun("HarnessFill", 1.0, (60.0, 0.0, -140.0))

    minimum = _bbox_point(stats, "bbox_min")
    maximum = _bbox_point(stats, "bbox_max")
    center = (minimum + maximum) * 0.5
    radius = cli_util.finite_number((maximum - minimum).length * 0.5, 0.0)
    radius = max(radius, 0.05)

    cam_data = bpy.data.cameras.new("HarnessCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam = bpy.data.objects.new("HarnessCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    lens = cli_util.finite_number(getattr(cam_data, "lens", 50.0), 50.0)
    sensor = cli_util.finite_number(getattr(cam_data, "sensor_width", 36.0), 36.0)
    if lens <= 0:
        lens = 50.0
    if sensor <= 0:
        sensor = 36.0
    cam_data.lens = lens
    cam_data.sensor_width = sensor
    fov = 2.0 * math.atan(sensor / (2.0 * lens))
    half_sin = math.sin(fov * 0.5)
    if not math.isfinite(half_sin) or half_sin <= 1e-6:
        half_sin = 0.5
    dist = cli_util.finite_number(radius / half_sin * 1.12, radius * 2.0)
    if dist <= 0:
        dist = max(radius * 2.0, 1.0)
    cam_data.clip_start = max(0.01, dist * 0.01)
    cam_data.clip_end = dist * 20.0 + 100.0

    # (name, azimuth degrees, elevation degrees)
    views = [
        ("front", -90.0, 18.0),
        ("right", 0.0, 18.0),
        ("back", 90.0, 18.0),
        ("iso", -40.0, 28.0),
    ]

    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    engine_note = _select_engine(scene)
    if engine_note:
        notes.append(engine_note)
    samples_note = _set_samples(scene, samples)
    if samples_note:
        notes.append(samples_note)
    if notes:
        stats.setdefault("warnings", []).extend(notes)

    rendered = []
    for name, az_deg, el_deg in views:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        direction = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        cam.location = center + direction * dist
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        path = os.path.join(out_dir, f"{name}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        problem = _render_problem(path)
        if problem is None:
            rendered.append(path)
        else:
            stats.setdefault("warnings", []).append(problem)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
    return rendered


def _parse_positive_int(raw, name):
    if isinstance(raw, bool):
        raise SystemExit(f"{name} must be a positive integer, got {raw!r}")
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(f"{name} must be a positive integer, got {raw!r}") from None
    if value <= 0:
        raise SystemExit(f"{name} must be greater than 0, got {value}.")
    return value


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("usage: blender --background --python blender_harness.py -- BUILD_SCRIPT OUT_DIR [RES] [SAMPLES]")
    build_script = os.path.abspath(argv[0])
    out_dir = os.path.abspath(argv[1])
    if not os.path.isfile(build_script):
        raise SystemExit(f"build script not found: {build_script}")
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise SystemExit(f"output folder is not a directory: {out_dir}")
    resolution = _parse_positive_int(argv[2], "resolution") if len(argv) > 2 else 512
    samples = _parse_positive_int(argv[3], "samples") if len(argv) > 3 else 16
    return build_script, out_dir, resolution, samples


def main():
    build_script, out_dir, resolution, samples = parse_args()
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"cannot create output folder {out_dir}: {exc}") from exc
    report = {
        "ok": False,
        "error": None,
        "error_stage": None,
        "error_type": None,
        "script": build_script,
        "seconds": 0.0,
        "renders": [],
        "objects": [],
        "checks": {},
        "warnings": [],
    }
    start = time.time()
    stage = "build"
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        runpy.run_path(build_script, run_name="__main__")
        stage = "analyze"
        report.update(analyze_scene())
        if report["objects"]:
            stage = "render"
            renders_dir = os.path.join(out_dir, "renders")
            report["renders"] = render_views(renders_dir, resolution, samples, report)
        stage = "save"
        blend_path = os.path.join(out_dir, "scene.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        report["blend"] = blend_path
        report["ok"] = True
    except Exception as exc:  # keep the report contract: any stage failure becomes report.json
        report["error"] = traceback.format_exc()
        report["error_stage"] = stage
        report["error_type"] = type(exc).__name__

    report["seconds"] = round(max(0.0, time.time() - start), 2)
    report = _json_safe(report)
    report_path = os.path.join(out_dir, "report.json")
    cli_util.write_utf8_json(report_path, report, indent=2)
    print(MARK_BEGIN, flush=True)
    print(json.dumps(report, allow_nan=False), flush=True)
    print(MARK_END, flush=True)


if __name__ == "__main__":
    main()
