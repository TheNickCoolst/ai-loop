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

import geometry_diag  # noqa: E402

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
            degenerate_faces += sum(1 for f in bm.faces if f.calc_area() < 1e-10)

            # Count separate shells (connected components of vertices) and
            # record the world-space bounding box of each shell.
            visited = set()
            for v in bm.verts:
                if v.index in visited:
                    continue
                stack = [v]
                visited.add(v.index)
                part_size = 0
                part_min = [1e18, 1e18, 1e18]
                part_max = [-1e18, -1e18, -1e18]
                while stack:
                    cur = stack.pop()
                    part_size += 1
                    w = mw @ cur.co
                    for axis in range(3):
                        if w[axis] < part_min[axis]:
                            part_min[axis] = w[axis]
                        if w[axis] > part_max[axis]:
                            part_max[axis] = w[axis]
                    for e in cur.link_edges:
                        other = e.other_vert(cur)
                        if other.index not in visited:
                            visited.add(other.index)
                            stack.append(other)
                if part_size > 0:
                    shells.append({
                        "name": f"{obj.name}.{loose_parts}",
                        "bbox_min": part_min,
                        "bbox_max": part_max,
                    })
                    loose_parts += 1

            for v in bm.verts:
                w = mw @ v.co
                bb_min.x = min(bb_min.x, w.x); bb_min.y = min(bb_min.y, w.y); bb_min.z = min(bb_min.z, w.z)
                bb_max.x = max(bb_max.x, w.x); bb_max.y = max(bb_max.y, w.y); bb_max.z = max(bb_max.z, w.z)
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

    layout = geometry_diag.diagnose(bb_min, bb_max, shells)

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
    max_dim = max(size.x, size.y, size.z) if objs else 0.0
    if objs and max_dim < 0.01:
        warnings.append("model is very small (< 0.01 m)")
    if max_dim > 100.0:
        warnings.append("model is very large (> 100 m)")
    if loose_parts > len(objs) and len(objs) > 0:
        warnings.append(f"model has {loose_parts} separate shells for {len(objs)} objects")
    if objs:
        warnings += geometry_diag.layout_warnings(layout)

    checks = {
        "has_mesh": bool(objs),
        "watertight": bool(objs) and total_faces > 0 and non_manifold_edges == 0,
        "no_loose_vertices": loose_verts == 0,
        "on_ground": bool(objs) and layout["on_ground"],
        "upright": bool(objs) and not layout["support"]["inverted_support"],
        "connected": bool(objs) and not layout["floating_parts"],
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
        "bbox_min": [round(x, 4) for x in bb_min],
        "bbox_max": [round(x, 4) for x in bb_max],
        "dimensions": [round(x, 4) for x in size],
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


def render_views(out_dir, resolution, samples, stats):
    scene = bpy.context.scene
    os.makedirs(out_dir, exist_ok=True)

    notes = []
    world_note = _setup_world()
    if world_note:
        notes.append(world_note)
    _add_sun("HarnessKey", 3.0, (50.0, 0.0, 35.0))
    _add_sun("HarnessFill", 1.0, (60.0, 0.0, -140.0))

    center = (Vector(stats["bbox_min"]) + Vector(stats["bbox_max"])) * 0.5
    radius = max((Vector(stats["bbox_max"]) - Vector(stats["bbox_min"])).length * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("HarnessCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam = bpy.data.objects.new("HarnessCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    fov = 2.0 * math.atan(cam_data.sensor_width / (2.0 * cam_data.lens))
    dist = radius / math.sin(fov * 0.5) * 1.12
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
        if os.path.exists(path):
            rendered.append(path)
    return rendered


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("usage: blender --background --python blender_harness.py -- BUILD_SCRIPT OUT_DIR [RES] [SAMPLES]")
    build_script = os.path.abspath(argv[0])
    out_dir = os.path.abspath(argv[1])
    resolution = int(argv[2]) if len(argv) > 2 else 512
    samples = int(argv[3]) if len(argv) > 3 else 16
    return build_script, out_dir, resolution, samples


def main():
    build_script, out_dir, resolution, samples = parse_args()
    os.makedirs(out_dir, exist_ok=True)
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

    report["seconds"] = round(time.time() - start, 2)
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(MARK_BEGIN, flush=True)
    print(json.dumps(report), flush=True)
    print(MARK_END, flush=True)


if __name__ == "__main__":
    main()
