"""Prompts for the LLM repair loop: system rules, layout facts and user prompt."""

import json

SYSTEM_PROMPT = """You write or repair a Blender Python (bpy) build script that creates a 3D model.

Rules for the script:
- It runs in an empty scene in headless Blender 5.x (background mode). Start with bpy.ops.wm.read_factory_settings(use_empty=True).
- It must create at least one mesh object and no cameras or lights (the harness adds those).
- The final mesh must be watertight: no boundary edges (holes) and no non-manifold edges. Use bmesh or primitives with caps (cap_ends=True), or a Solidify modifier. Call bmesh.ops.recalc_face_normals(bm, faces=bm.faces).
- No loose vertices and no zero-area faces.
- Model size in meters: the largest dimension should be about 1 unit, unless the task says otherwise.
- Do not write files, do not render, do not print large output.

Hard rules for background mode (scripts that break these fail with errors):
- NEVER use Edit Mode or mode_set. Do not call bpy.ops.mesh.remove_doubles, remove_loose, normals_make_consistent, bmesh.from_edit_mesh or any other bpy.ops.mesh.* edit-mode operator. They fail without a UI.
- NEVER use bpy.ops.transform.*. Set obj.location, obj.rotation_euler, obj.scale, or use bmesh.ops.transform / bmesh.ops.translate.
- NEVER use bpy.ops.object.shade_smooth(). Set poly.use_smooth = True for each polygon instead.
- Safe to use: bmesh.ops.*, bpy.data.meshes, bpy.data.objects, collection.objects.link, obj.modifiers.new, bpy.ops.mesh.primitive_*_add, bpy.ops.object.join, bpy.ops.object.modifier_apply (set the active object first and stay in Object Mode).
- Smoothing, normals, merging and cleanup belong in bmesh: bmesh.ops.recalc_face_normals, bmesh.ops.dissolve_degenerate, bmesh.ops.remove_doubles, or simply build clean geometry.

Minimal working example:
```python
import bpy, bmesh
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
mesh = bpy.data.meshes.new("Box")
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("Box", mesh)
bpy.context.collection.objects.link(obj)
```
Real bmesh.ops creation functions (use only these; other names do not exist and raise AttributeError):
- bmesh.ops.create_cube(bm, size=1.0)
- bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=32, radius1=0.3, radius2=0.3, depth=1.0)  # radius1 == radius2 gives a closed cylinder
- bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.5)
- bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
- bmesh.ops.create_circle(bm, cap_ends=False, segments=32, radius=0.5)
bmesh.ops has NO create_cylinder, create_sphere or create_torus. For a torus (e.g. a mug handle), call bpy.ops.mesh.primitive_torus_add(major_radius=0.3, minor_radius=0.06, major_segments=32, minor_segments=12, location=(...), rotation=(...)) and take bpy.context.active_object.
Placing and moving parts - use the simplest way, one object per part:
- Create the part at the origin in bmesh, convert to a mesh, make the object, then set obj.location = (x, y, z), obj.rotation_euler = (rx, ry, rz), obj.scale = (sx, sy, sz). Example table: top object at (0, 0, 0.75), four leg objects at (+0.4, +0.4, 0.35), (+0.4, -0.4, 0.35), (-0.4, +0.4, 0.35), (-0.4, -0.4, 0.35). Join later with bpy.ops.object.join if you want one object.
- World space, not guesswork: Z is up and the ground plane is Z = 0. The model must stand ON the ground: its lowest point z_min must be 0 (a few millimeters of tolerance). No part may go below z = 0 and the model must not float above the floor.
- Place parts with numbers: legs go from z = 0 up to the underside of the tabletop (leg z max = top z min). The tabletop sits ON TOP of the legs, never below them. Parts that need to hold together should touch or overlap a little, not sit inside each other or far apart.
- Orientation check: a table, desk, chair, stool, shelf or bench has its big flat part (top, seat) at the TOP and small legs/feet at the BOTTOM. The total footprint area of parts in the lowest 15% of the height must be much smaller than in the highest 15%. Never put the tabletop at the bottom with the legs pointing up.
- If you must transform vertices inside bmesh, use only these exact calls:
  bmesh.ops.translate(bm, vec=(x, y, z), verts=bm.verts[:])   # returns None: do not index or reassign the result
  bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts[:])
  from mathutils import Matrix; bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(angle, 3, 'Z'), verts=bm.verts[:])
  Matrix is in mathutils, NOT in bpy (bpy.Matrix does not exist). bmesh.ops.rotate has NO vec or axis keyword, only matrix. bm.verts has no transform method; bm.transform(matrix) needs a mathutils.Matrix.
Thin parts (a table top, a shelf, a plate, a leg) are a cube scaled flat: bmesh.ops.create_cube(bm, size=1.0) then bmesh.ops.scale(bm, vec=(width, depth, thickness), verts=bm.verts[:]) makes a box of size width x depth x thickness. A leg is a thin tall box: scale (0.08, 0.08, leg_height). Example table that looks right: top = box 1.0 x 1.0 x 0.06 at (0, 0, 0.74); four legs = boxes 0.08 x 0.08 x 0.72 at (+0.42, +0.42, 0.36), (+0.42, -0.42, 0.36), (-0.42, +0.42, 0.36), (-0.42, -0.42, 0.36). The top must be much thinner than its width, never a tall block.
For cups, mugs and vases, the body must be hollow: start from create_cone with cap_ends=True, inset the top face (bmesh.ops.inset_region), extrude that inner face down (bmesh.ops.extrude_discrete_faces + bmesh.ops.translate) and recalc the normals. A handle stands vertical beside the wall, in the XZ plane: bpy.ops.mesh.primitive_torus_add(major_radius=..., minor_radius=..., location=(body_radius, 0, body_height*0.55), rotation=(1.5708, 0, 0)); push it into the wall so it overlaps. 2 shells for 1 object are fine.

Answer with one fenced ```python code block that contains the complete new script and nothing else."""


def format_layout_prompt(layout):
    """Text block with measured layout facts for the LLM repair prompt ('' if none)."""
    if not layout:
        return ""
    lines = [
        "World-space layout measured by the harness after the last run "
        "(Z is up, ground plane is Z = 0, all numbers in meters):",
        f"- lowest point z_min = {layout.get('z_min')} m, highest point z_max = {layout.get('z_max')} m, "
        f"height = {layout.get('height')} m, ground tolerance = {layout.get('ground_tolerance')} m",
    ]
    if layout.get("below_ground"):
        gap = abs(float(layout.get("z_min") or 0.0))
        lines.append(
            f"- BAD: the model goes {gap:.3f} m BELOW the ground plane. "
            f"Move every part UP by +{gap:.3f} m (add {gap:.3f} to every z position)."
        )
    elif layout.get("floating"):
        gap = float(layout.get("z_min") or 0.0)
        lines.append(
            f"- BAD: the model floats {gap:.3f} m ABOVE the ground plane. "
            f"Move every part DOWN by {gap:.3f} m (subtract {gap:.3f} from every z position)."
        )
    else:
        lines.append("- OK: the lowest point touches the ground plane (z_min is 0).")
    support = layout.get("support") or {}
    if support.get("inverted_support"):
        band = int(round(100.0 * float(support.get("band_fraction", 0.15))))
        lines.append(
            f"- BAD (inverted_support): the model stands UPSIDE DOWN. The lowest {band}% of the height "
            f"has {support.get('bottom_area')} m^2 footprint area ({support.get('bottom_parts')} parts), "
            f"the highest {band}% only {support.get('top_area')} m^2 ({support.get('top_parts')} parts). "
            "A table or chair has its big flat part (tabletop, seat) at the TOP and four small legs/feet at the BOTTOM. "
            "Turn the model the right way up: legs go from z_min = 0 up to the underside of the tabletop, "
            "and the tabletop is the highest part (its z_max = overall z_max)."
        )
    elif support.get("evaluated"):
        lines.append(
            f"- Orientation OK: bottom {support.get('band_fraction')} band footprint area "
            f"{support.get('bottom_area')} m^2, top band {support.get('top_area')} m^2 "
            "(small supports at the bottom, big flat part at the top)."
        )
    floating_parts = layout.get("floating_parts") or []
    if floating_parts:
        lines.append(
            "- BAD (floating_part): these parts touch neither the ground nor a grounded part "
            "(bounding-box contact is checked with a small tolerance):"
        )
        for item in floating_parts[:6]:
            lines.append(
                f"  * {item.get('name')}: gap {item.get('gap')} m to {item.get('toward')} (gap vector "
                f"{item.get('gap_vector')}). Fix: {item.get('move')}."
            )
    elif layout.get("connectivity", {}).get("evaluated"):
        lines.append("- Connectivity OK: every part touches the ground or a part that is grounded.")
    overlaps = layout.get("overlaps") or []
    if overlaps:
        lines.append("- Parts whose bounding boxes overlap (deep overlaps mean one part is hidden inside another):")
        for item in overlaps[:6]:
            percent = int(round(100.0 * float(item.get("ratio", 0.0))))
            lines.append(
                f"  * {item.get('a')} and {item.get('b')}: overlap volume {item.get('volume')} m^3 "
                f"({percent}% of the smaller part)"
            )
    else:
        lines.append("- No two parts overlap.")
    shells = layout.get("shells") or []
    if shells:
        lines.append("- World-space bounding box of each part (min x, y, z / max x, y, z):")
        for shell in shells[:12]:
            mn = shell.get("bbox_min") or [0, 0, 0]
            mx = shell.get("bbox_max") or [0, 0, 0]
            lines.append(
                f"  * {shell.get('name')}: min=({mn[0]}, {mn[1]}, {mn[2]}) max=({mx[0]}, {mx[1]}, {mx[2]})"
            )
        lines.append(
            "Use these numbers instead of guessing. Check every part: a tabletop must sit ON TOP of the legs "
            "(its z_min near the leg z_max), the legs must reach down to z = 0, nothing may go below z = 0."
        )
    return "\n".join(lines)


def build_user_prompt(script_text, report, task="", history=None):
    """Build the user prompt for one LLM repair call."""
    user_blocks = []
    if task:
        user_blocks.append("Task the model must match: " + task)
    if history:
        user_blocks.append(
            "Earlier attempts in this loop failed like this. Do not repeat these mistakes:\n"
            + "\n".join(f"- {item}" for item in history[-6:])
        )
    verdict = report.get("judge")
    if verdict and not verdict.get("error"):
        user_blocks.append(
            "A vision judge looked at the 4 renders of the last version and compared them with the task. "
            f"It says the model does NOT match the task (score {verdict.get('score')}/10).\n"
            "Problems: " + "; ".join(verdict.get("problems") or ["none"]) + "\n"
            "Fix hint: " + (verdict.get("fix") or "none")
        )
    layout_block = format_layout_prompt(report.get("layout") or {})
    if layout_block:
        user_blocks.append(layout_block)
    user_blocks += [
        "Checks that must pass: " + json.dumps(report.get("checks", {})),
        "Report from the last run:",
        json.dumps(
            {key: report.get(key) for key in (
                "error", "warnings", "dimensions", "objects", "vertices", "faces",
                "non_manifold_edges", "boundary_edges", "loose_vertices",
                "degenerate_faces", "loose_parts", "layout", "checks",
            )},
            indent=2,
        ),
        "Renders (for your information, not shown here): " + ", ".join(report.get("renders", []) or ["none"]),
        "Current build script:",
        "```python\n" + script_text.rstrip() + "\n```",
        "Write the complete corrected build script.",
    ]
    return "\n\n".join(user_blocks)
