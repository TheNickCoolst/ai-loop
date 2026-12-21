#!/usr/bin/env python3
"""Automatic repair loop: run a build script, check it, fix it, run again.

  python3 ai-loop/loop.py ai-loop/example_open_plate.py
  python3 ai-loop/loop.py my_model.py --max-rounds 6 --fixer rules
  BLENDER_AI_LLM_URL=http://localhost:11434/v1 BLENDER_AI_LLM_MODEL=qwen2.5-coder \\
      python3 ai-loop/loop.py my_model.py --fixer llm

Each round runs the current build script in Blender (through run.py), reads the
report, and if a check fails, asks a fixer for a new version of the script.

Fixers:
  rules  offline, deterministic: closes open meshes (Solidify), removes loose
         vertices and degenerate faces, scales the model to the target size,
         and moves the model so its lowest point touches the ground (z = 0).
  llm    any OpenAI-compatible /chat/completions endpoint. It gets the current
         script, the report JSON, and the check rules, and returns a full new
         script. Needs BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL (optional
         BLENDER_AI_LLM_KEY).
  auto   uses llm when BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL are set,
         else rules.

  python3 ai-loop/loop.py my_model.py --diagnose-only

The loop stops when all checks pass, when a round makes no progress, when the
fixer has no fix, or when --max-rounds is reached.

--diagnose-only is a fast pre-flight check: one Blender run, no fixer, no LLM
and no vision judge. It prints one compact JSON with the checks build,
on_ground, upright, connected and overlaps, and exits 0 (pass) or 1 (fail).
Output: ai-loop/out/<script name>-loop/
  round_1/ ... round_N/   build.py, report.json, renders/, scene.blend
  final.py                the last script that passed all checks (or the last try)
  history.json            one entry per round
Exit code 0: a round passed all checks. Exit code 1: stopped without success.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geometry_diag  # noqa: E402
import judge as judge_mod  # noqa: E402

RUN = os.path.join(HERE, "run.py")
RULE_BEGIN = "# >>> auto-fix"
RULE_END = "# <<< auto-fix"
RULE_STATE_PREFIX = "# auto-fix-state: "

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


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    for name in ("max_rounds", "timeout", "res", "samples"):
        value = getattr(args, name)
        if value <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be greater than 0, got {value}.")
    if args.target_size <= 0:
        raise SystemExit(f"--target-size must be greater than 0, got {args.target_size}.")
    if not 1 <= args.min_score <= 10:
        raise SystemExit(f"--min-score must be between 1 and 10, got {args.min_score}.")


def strip_rule_block(text):
    """Remove a previous auto-fix block so fixes do not pile up."""
    pattern = re.compile(r"\n*" + re.escape(RULE_BEGIN) + r".*?" + re.escape(RULE_END) + r"\n*", re.S)
    return pattern.sub("\n", text).rstrip() + "\n"


def read_rule_state(script_text):
    """Read the fix state saved in the auto-fix block, or {} when there is none."""
    match = re.search(re.escape(RULE_BEGIN) + r".*?" + re.escape(RULE_END), script_text or "", re.S)
    if not match:
        return {}
    for line in match.group(0).splitlines():
        if line.startswith(RULE_STATE_PREFIX):
            try:
                state = json.loads(line[len(RULE_STATE_PREFIX):])
            except json.JSONDecodeError:
                return {}
            return state if isinstance(state, dict) else {}
    return {}


def merge_floating_moves(previous, current):
    """Combine earlier and new floating moves (same objects: add the vectors).

    Every round runs the whole auto-fix block again from the original script, so
    a move that worked must stay in the block, and a new gap vector is added to
    the old one.
    """
    merged = {}
    order = []
    for source in (previous or [], current or []):
        for item in source:
            if isinstance(item, dict):
                names, delta = item.get("objects"), item.get("delta")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                names, delta = item
            else:
                continue
            if not names or not delta:
                continue
            try:
                key = tuple(str(name) for name in names)
                values = [float(delta[i]) if i < len(delta) else 0.0 for i in range(3)]
            except (TypeError, ValueError):
                continue
            if not key:
                continue
            if key not in merged:
                order.append(key)
                merged[key] = [0.0, 0.0, 0.0]
            for axis in range(3):
                merged[key][axis] += values[axis]
    moves = []
    for key in order:
        delta = [round(value, 4) for value in merged[key]]
        if all(abs(value) < 1e-9 for value in delta):
            continue
        moves.append({
            "objects": list(key),
            "delta": delta,
            "move": "move " + ", ".join(key) + " by the measured gap",
        })
    return moves


def _shell_object_name(shell_name, objects):
    """Match a harness shell name (obj name + '.N') to its object name."""
    best = None
    for obj in objects or []:
        if shell_name == obj or shell_name.startswith(obj + "."):
            if best is None or len(obj) > len(best):
                best = obj
    return best


def floating_obj_moves(report):
    """Whole-object moves for floating parts, derived from layout.floating_parts.

    Returns a list of {"objects": [names], "delta": [dx, dy, dz], "move": text}.
    A move is only returned when every shell of the moved object belongs to
    the floating component, so a grounded shell of the same object is never
    pushed off the ground.
    """
    layout = report.get("layout") or {}
    floating = layout.get("floating_parts") or []
    if not floating:
        return []
    objects = [str(name) for name in (report.get("objects") or [])]
    shells = layout.get("shells") or []
    total_shells = int(report.get("loose_parts") or 0)
    if total_shells and len(shells) < total_shells:
        return []  # shell list is truncated: cannot verify which object a shell belongs to
    moves = []
    for item in floating:
        if not isinstance(item, dict):
            continue
        parts = [str(part) for part in (item.get("parts") or ([item.get("name")] if item.get("name") else []))]
        vector = item.get("gap_vector") or [0.0, 0.0, 0.0]
        delta = []
        for axis in range(3):
            value = -float(vector[axis]) if axis < len(vector) else 0.0
            delta.append(round(value, 4))
        if all(abs(value) < 1e-9 for value in delta):
            continue
        names = []
        ok = True
        for part in parts:
            obj = _shell_object_name(part, objects)
            if obj is None:
                ok = False
                break
            if obj not in names:
                names.append(obj)
        if not ok or not names:
            continue
        part_set = set(parts)
        for shell in shells:
            shell_name = str(shell.get("name", ""))
            owner = _shell_object_name(shell_name, names)
            if owner is not None and shell_name not in part_set:
                ok = False
                break
        if not ok:
            continue
        moves.append({
            "objects": names,
            "delta": delta,
            "move": str(item.get("move") or f"move {', '.join(names)}"),
        })
    return moves


def build_rule_block(*, cleanup, solidify, scale, target_size, ground=False, floating=()):
    state = {
        "cleanup": bool(cleanup),
        "solidify": bool(solidify),
        "scale": bool(scale),
        "target_size": float(target_size),
        "ground": bool(ground),
        "moves": [[list(move["objects"]), list(move["delta"])] for move in floating],
    }
    lines = [
        RULE_BEGIN + " (generated by ai-loop rules fixer)",
        RULE_STATE_PREFIX + json.dumps(state, sort_keys=True),
        "import bmesh as _bmesh, bpy as _bpy",
        "_fix_objs = [o for o in _bpy.context.scene.objects if o.type == 'MESH']",
    ]
    if cleanup:
        lines += [
            "for _o in _fix_objs:",
            "    _bm = _bmesh.new()",
            "    _bm.from_mesh(_o.data)",
            "    _loose = [v for v in _bm.verts if not v.link_edges]",
            "    if _loose:",
            "        _bmesh.ops.delete(_bm, geom=_loose, context='VERTS')",
            "    _bmesh.ops.dissolve_degenerate(_bm, dist=1e-6, edges=_bm.edges[:])",
            "    _bm.to_mesh(_o.data)",
            "    _bm.free()",
            "    _o.data.update()",
        ]
    if solidify:
        lines += [
            "for _o in _fix_objs:",
            "    if not any(m.type == 'SOLIDIFY' for m in _o.modifiers):",
            "        _m = _o.modifiers.new('AutoSolidify', 'SOLIDIFY')",
            "        _m.thickness = 0.02",
            "        _m.offset = 1.0",
        ]
    if scale:
        lines += [
            f"_fix_target = {float(target_size)!r}",
            "_max = max((max(o.dimensions) for o in _fix_objs), default=0.0)",
            "if _max > 0.0:",
            "    _f = _fix_target / _max",
            "    for _o in _fix_objs:",
            "        for _v in _o.data.vertices:",
            "            _v.co *= _f",
            "        _o.data.update()",
        ]
    if floating:
        lines += [
            "# floating parts: move whole objects by the measured gap vector",
            "_fix_moves = " + repr([[list(move["objects"]), list(move["delta"])] for move in floating]),
            "for _names, _d in _fix_moves:",
            "    for _n in _names:",
            "        _o = _bpy.data.objects.get(_n)",
            "        if _o is not None:",
            "            _o.location.x += _d[0]",
            "            _o.location.y += _d[1]",
            "            _o.location.z += _d[2]",
        ]
    if ground:
        lines += [
            "if _fix_objs:",
            "    _bpy.context.view_layer.update()  # object locations are only in matrix_world after an update",
            "    _min_z = min((_o.matrix_world @ _v.co).z for _o in _fix_objs for _v in _o.data.vertices)",
            "    if abs(_min_z) > 1e-6:",
            "        for _o in _fix_objs:",
            "            _o.location.z -= _min_z",
        ]
    lines.append(RULE_END)
    return "\n".join(lines) + "\n"


def rule_fix(script_text, report, target_size):
    """Return (new_script, description) or (None, reason)."""
    if report.get("error"):
        return None, "the build script raised an error; the rules fixer cannot repair code"
    if not report.get("objects"):
        return None, "no mesh object in the scene; the rules fixer cannot build geometry"

    checks = report.get("checks", {})
    dims = report.get("dimensions", [0.0, 0.0, 0.0])
    max_dim = max(dims) if dims else 0.0

    need_cleanup = (not checks.get("no_loose_vertices")) or report.get("degenerate_faces", 0) > 0
    need_solidify = not checks.get("watertight")
    need_scale = max_dim <= 0.0 or abs(max_dim - target_size) / target_size > 0.25
    on_ground = checks.get("on_ground")
    if on_ground is None:
        on_ground = (report.get("layout") or {}).get("on_ground", True)
    need_ground = not on_ground
    connected = checks.get("connected")
    if connected is None:
        connected = not (report.get("layout") or {}).get("floating_parts")
    need_connected = not connected
    moves = floating_obj_moves(report) if need_connected else []
    need_move = bool(moves)

    if not (need_cleanup or need_solidify or need_scale or need_ground or need_move):
        if need_connected:
            return None, (
                "the floating parts cannot be moved by the rules fixer "
                "(only whole objects with a clear gap can be moved); the LLM fixer can repair this"
            )
        return None, "no rule matches the remaining problems"

    # Keep earlier fixes: the whole block runs again from the original script,
    # so dropping a rule that already worked would undo it.
    previous = read_rule_state(script_text)
    cleanup, solidify, scale, ground = need_cleanup, need_solidify, need_scale, need_ground
    if previous:
        cleanup = cleanup or bool(previous.get("cleanup"))
        solidify = solidify or bool(previous.get("solidify"))
        scale = scale or bool(previous.get("scale"))
        ground = ground or bool(previous.get("ground"))
        if scale and not need_scale and previous.get("target_size"):
            target_size = float(previous["target_size"])
        moves = merge_floating_moves(previous.get("moves") or [], moves)
    need_move = bool(moves)

    base = strip_rule_block(script_text)
    block = build_rule_block(
        cleanup=cleanup, solidify=solidify, scale=scale,
        target_size=target_size, ground=ground, floating=moves,
    )
    parts = []
    if need_cleanup:
        parts.append("remove loose vertices / degenerate faces")
    if need_solidify:
        parts.append("add Solidify modifier to close open meshes")
    if need_scale:
        parts.append(f"scale model from {max_dim:.3f} to {target_size} m")
    if need_move:
        parts.extend(move["move"] for move in moves)
    if need_ground:
        parts.append("move model so its lowest point touches the ground plane (z = 0)")
    return base + "\n" + block, "; ".join(parts)


def extract_code(text, exclude=None):
    """Take the Python code out of a model reply. A block equal to `exclude` is ignored."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    blocks = [block.strip() for block in blocks if block.strip()]
    if exclude:
        wanted = exclude.strip()
        different = [block for block in blocks if block != wanted]
        if different:
            blocks = different
    if blocks:
        code = max(blocks, key=len).strip()
    else:
        code = text.strip()
    if not code:
        return None
    if not re.search(r"^\s*(import|from)\s+\w+", code, re.M):
        return None
    return code + "\n"


def chat_completion(cfg, system_prompt, user_prompt, *, temperature=0.1, max_tokens=4000):
    """One chat completion call. Returns the reply text or raises RuntimeError."""
    url = cfg["url"].rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if cfg.get("key"):
        headers["Authorization"] = f"Bearer {cfg['key']}"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    data = None
    last_exc = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read(2_000_000).decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except ValueError as exc:
                last_exc = f"reply is not valid JSON: {exc}"
                break
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        raise RuntimeError(f"LLM endpoint failed: {last_exc}")
    try:
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("reply content is not text")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"could not read the LLM reply: {exc}") from exc
    return content


def llm_fix(script_text, report, cfg, task="", history=None):
    """Return (new_script, description) or (None, reason)."""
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
    layout = report.get("layout") or {}
    if layout:
        layout_lines = [
            "World-space layout measured by the harness after the last run "
            "(Z is up, ground plane is Z = 0, all numbers in meters):",
            f"- lowest point z_min = {layout.get('z_min')} m, highest point z_max = {layout.get('z_max')} m, "
            f"height = {layout.get('height')} m, ground tolerance = {layout.get('ground_tolerance')} m",
        ]
        if layout.get("below_ground"):
            gap = abs(float(layout.get("z_min") or 0.0))
            layout_lines.append(
                f"- BAD: the model goes {gap:.3f} m BELOW the ground plane. "
                f"Move every part UP by +{gap:.3f} m (add {gap:.3f} to every z position)."
            )
        elif layout.get("floating"):
            gap = float(layout.get("z_min") or 0.0)
            layout_lines.append(
                f"- BAD: the model floats {gap:.3f} m ABOVE the ground plane. "
                f"Move every part DOWN by {gap:.3f} m (subtract {gap:.3f} from every z position)."
            )
        else:
            layout_lines.append("- OK: the lowest point touches the ground plane (z_min is 0).")
        support = layout.get("support") or {}
        if support.get("inverted_support"):
            band = int(round(100.0 * float(support.get("band_fraction", 0.15))))
            layout_lines.append(
                f"- BAD (inverted_support): the model stands UPSIDE DOWN. The lowest {band}% of the height "
                f"has {support.get('bottom_area')} m^2 footprint area ({support.get('bottom_parts')} parts), "
                f"the highest {band}% only {support.get('top_area')} m^2 ({support.get('top_parts')} parts). "
                "A table or chair has its big flat part (tabletop, seat) at the TOP and four small legs/feet at the BOTTOM. "
                "Turn the model the right way up: legs go from z_min = 0 up to the underside of the tabletop, "
                "and the tabletop is the highest part (its z_max = overall z_max)."
            )
        elif support.get("evaluated"):
            layout_lines.append(
                f"- Orientation OK: bottom {support.get('band_fraction')} band footprint area "
                f"{support.get('bottom_area')} m^2, top band {support.get('top_area')} m^2 "
                "(small supports at the bottom, big flat part at the top)."
            )
        floating_parts = layout.get("floating_parts") or []
        if floating_parts:
            layout_lines.append(
                "- BAD (floating_part): these parts touch neither the ground nor a grounded part "
                "(bounding-box contact is checked with a small tolerance):"
            )
            for item in floating_parts[:6]:
                layout_lines.append(
                    f"  * {item.get('name')}: gap {item.get('gap')} m to {item.get('toward')} (gap vector "
                    f"{item.get('gap_vector')}). Fix: {item.get('move')}."
                )
        elif layout.get("connectivity", {}).get("evaluated"):
            layout_lines.append(
                "- Connectivity OK: every part touches the ground or a part that is grounded."
            )
        overlaps = layout.get("overlaps") or []
        if overlaps:
            layout_lines.append(
                "- Parts whose bounding boxes overlap (deep overlaps mean one part is hidden inside another):"
            )
            for item in overlaps[:6]:
                percent = int(round(100.0 * float(item.get("ratio", 0.0))))
                layout_lines.append(
                    f"  * {item.get('a')} and {item.get('b')}: overlap volume {item.get('volume')} m^3 "
                    f"({percent}% of the smaller part)"
                )
        else:
            layout_lines.append("- No two parts overlap.")
        shells = layout.get("shells") or []
        if shells:
            layout_lines.append("- World-space bounding box of each part (min x, y, z / max x, y, z):")
            for shell in shells[:12]:
                mn = shell.get("bbox_min") or [0, 0, 0]
                mx = shell.get("bbox_max") or [0, 0, 0]
                layout_lines.append(
                    f"  * {shell.get('name')}: min=({mn[0]}, {mn[1]}, {mn[2]}) max=({mx[0]}, {mx[1]}, {mx[2]})"
                )
            layout_lines.append(
                "Use these numbers instead of guessing. Check every part: a tabletop must sit ON TOP of the legs "
                "(its z_min near the leg z_max), the legs must reach down to z = 0, nothing may go below z = 0."
            )
        user_blocks.append("\n".join(layout_lines))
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
    prompt = "\n\n".join(user_blocks)
    reason = "no reply"
    for attempt in range(3):
        try:
            content = chat_completion(cfg, SYSTEM_PROMPT, prompt)
        except RuntimeError as exc:
            reason = str(exc)
            time.sleep(1.5)
            continue
        code = extract_code(content, exclude=script_text)
        if code is not None and code != script_text:
            return code, f"LLM ({cfg['model']}) rewrote the script"
        reason = "the LLM reply had no new Python code" if code is None else "the LLM returned the unchanged script"
        prompt += (
            f"\n\nYour last reply was not usable ({reason}). "
            "You MUST return a different, complete script that solves the problems listed above. "
            "Answer with one ```python code block only."
        )
    return None, reason


def pick_fixer(args):
    env_url = os.environ.get("BLENDER_AI_LLM_URL", "")
    env_model = os.environ.get("BLENDER_AI_LLM_MODEL", "")
    if args.fixer == "rules":
        return "rules", None
    cfg = {
        "url": args.llm_url or env_url,
        "model": args.llm_model or env_model,
        "key": args.llm_key or os.environ.get("BLENDER_AI_LLM_KEY", ""),
    }
    if args.fixer == "llm":
        if not cfg["url"] or not cfg["model"]:
            raise SystemExit("--fixer llm needs --llm-url and --llm-model, or BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL.")
        return "llm", cfg
    if cfg["url"] and cfg["model"]:
        return "llm", cfg
    return "rules", None


def diagnose_only(args, start_script):
    """Pre-flight check: one Blender run, compact JSON, no fixer, no LLM, no judge."""
    stem = os.path.splitext(os.path.basename(start_script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem + "-preflight")
    round_dir = os.path.join(out_dir, "preflight")
    os.makedirs(round_dir, exist_ok=True)
    round_script = os.path.join(round_dir, "build.py")
    shutil.copyfile(start_script, round_script)
    report = run_round(round_script, round_dir, args)
    summary = geometry_diag.preflight_report(report)
    summary["script"] = start_script
    summary["out_dir"] = out_dir
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


def run_round(script_path, round_dir, args):
    cmd = [
        sys.executable, RUN, script_path,
        "--out", round_dir,
        "--res", str(args.res),
        "--samples", str(args.samples),
        "--timeout", str(args.timeout),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    report_path = os.path.join(round_dir, "report.json")
    report = None
    if os.path.exists(report_path):
        try:
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
        except (OSError, ValueError):
            report = None
    if report is None:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1500:]
        return {"ok": False, "error": "Blender run failed without a report:\n" + tail,
                "checks": {}, "warnings": [], "objects": [], "renders": []}
    return report


def passed(report):
    return bool(report.get("ok")) and not report.get("error") and all(
        bool(value) for value in report.get("checks", {}).values()
    )


def signature(report):
    raw = json.dumps({
        "error": (report.get("error") or "").strip().splitlines()[-1:] or "",
        "checks": report.get("checks", {}),
        "warnings": report.get("warnings", []),
        "dims": report.get("dimensions", []),
        "layout": {
            key: (report.get("layout") or {}).get(key) for key in ("z_min", "z_max", "on_ground")
        },
        "support_inverted": ((report.get("layout") or {}).get("support") or {}).get("inverted_support"),
        "floating_parts": sorted(
            item.get("name", "")
            for item in ((report.get("layout") or {}).get("floating_parts") or [])
            if isinstance(item, dict)
        ),
    }, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def print_round(index, total, report, fix_desc=None, fix_reason=None, verdict=None, judge_ok=None):
    if report.get("error"):
        state = "ERROR"
    elif passed(report):
        state = "PASS"
    else:
        failed = [k for k, v in report.get("checks", {}).items() if not v]
        state = "FAIL (" + ", ".join(failed) + ")"
    dims = report.get("dimensions", [0, 0, 0])
    print(f"Round {index}/{total}: {state}  "
          f"dims={dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m  "
          f"non-manifold={report.get('non_manifold_edges', 0)}  "
          f"shells={report.get('loose_parts', 0)}", flush=True)
    for warning in report.get("warnings", []):
        print(f"  warning: {warning}", flush=True)
    layout = report.get("layout") or {}
    if layout:
        support = layout.get("support") or {}
        upright = "" if not support.get("inverted_support") else ", upright: NO (inverted_support)"
        floating = layout.get("floating_parts") or []
        floating_note = "" if not floating else ", floating parts: NO (" + ", ".join(
            str(item.get("name", "?")) for item in floating[:4]
        ) + ")"
        print(f"  layout: z_min={layout.get('z_min', 0):.3f} m, z_max={layout.get('z_max', 0):.3f} m, "
              f"on ground: {'yes' if layout.get('on_ground') else 'NO'}{upright}{floating_note}, "
              f"overlapping part pairs: {len(layout.get('overlaps') or [])}", flush=True)
    if report.get("error"):
        for line in report["error"].strip().splitlines()[-4:]:
            print(f"  error: {line}", flush=True)
    if verdict:
        if verdict.get("error"):
            print(f"  judge: unavailable ({verdict['error']})", flush=True)
        else:
            print(f"  judge: {'PASS' if judge_ok else 'FAIL'}  score={verdict.get('score')}/10", flush=True)
            for problem in verdict.get("problems") or []:
                print(f"    problem: {problem}", flush=True)
            if verdict.get("fix"):
                print(f"    judge fix: {verdict['fix']}", flush=True)
    if fix_desc:
        print(f"  fix: {fix_desc}", flush=True)
    if fix_reason:
        print(f"  stop: {fix_reason}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="Blender bpy build script to start from")
    parser.add_argument("--out", help="output folder (default: ai-loop/out/<script name>-loop)")
    parser.add_argument("--max-rounds", type=int, default=5, help="maximum Blender runs (default 5)")
    parser.add_argument("--fixer", choices=("auto", "rules", "llm"), default="auto")
    parser.add_argument("--target-size", type=float, default=1.0, help="target largest dimension in meters (default 1.0)")
    parser.add_argument("--task", default="", help="text description of the model; passed to the LLM fixer so repairs keep the goal")
    parser.add_argument("--res", type=int, default=512, help="render resolution passed to run.py")
    parser.add_argument("--samples", type=int, default=16, help="render samples passed to run.py")
    parser.add_argument("--timeout", type=int, default=300, help="Blender timeout per round in seconds")
    parser.add_argument("--llm-url", default="", help="OpenAI-compatible base URL")
    parser.add_argument("--llm-model", default="", help="model id")
    parser.add_argument("--llm-key", default="", help="API key (prefer BLENDER_AI_LLM_KEY env var)")
    parser.add_argument("--judge-url", default="", help="vision model base URL (default: --llm-url or BLENDER_AI_VISION_URL)")
    parser.add_argument("--judge-model", default="", help="vision model id; enables the vision judge when set")
    parser.add_argument("--judge-key", default="", help="vision model key (default: BLENDER_AI_VISION_KEY)")
    parser.add_argument("--min-score", type=int, default=7, help="vision judge score needed to pass (default 7)")
    parser.add_argument("--diagnose-only", action="store_true",
                        help="pre-flight check only: one Blender run, compact JSON, no fixer, no LLM, no vision judge")
    args = parser.parse_args()
    validate_args(args)

    start_script = os.path.abspath(args.script)
    if not os.path.exists(start_script):
        raise SystemExit(f"build script not found: {start_script}")
    if args.diagnose_only:
        return diagnose_only(args, start_script)
    fixer_name, llm_cfg = pick_fixer(args)

    judge_model = args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "")
    judge_url = args.judge_url or os.environ.get("BLENDER_AI_VISION_URL", "")
    if judge_model and not judge_url and llm_cfg:
        judge_url = llm_cfg["url"]
    if judge_model and not judge_url:
        raise SystemExit("--judge-model needs --judge-url or BLENDER_AI_VISION_URL (or --llm-url).")
    judge_key = args.judge_key or os.environ.get("BLENDER_AI_VISION_KEY", "") or (llm_cfg or {}).get("key", "")
    judge_enabled = bool(judge_model)
    if judge_enabled and not args.task:
        raise SystemExit("The vision judge needs a task description: pass --task \"...\".")

    stem = os.path.splitext(os.path.basename(start_script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem + "-loop")
    os.makedirs(out_dir, exist_ok=True)

    with open(start_script, encoding="utf-8") as handle:
        current_text = handle.read()
    fixed_path = os.path.join(out_dir, "current.py")
    with open(fixed_path, "w", encoding="utf-8") as handle:
        handle.write(current_text)

    history = []
    attempt_log = []
    last_sig = None
    ok = False
    stop_reason = "maximum rounds reached"

    for round_index in range(1, args.max_rounds + 1):
        round_dir = os.path.join(out_dir, f"round_{round_index}")
        os.makedirs(round_dir, exist_ok=True)
        round_script = os.path.join(round_dir, "build.py")
        with open(round_script, "w", encoding="utf-8") as handle:
            handle.write(current_text)

        report = run_round(round_script, round_dir, args)
        checks_ok = passed(report)
        entry = {
            "round": round_index,
            "passed": False,
            "checks": report.get("checks", {}),
            "warnings": report.get("warnings", []),
            "error": report.get("error"),
            "dimensions": report.get("dimensions", []),
            "renders": report.get("renders", []),
            "judge": None,
            "fix": None,
            "stop": None,
        }

        verdict = None
        judge_ok = True
        if checks_ok and judge_enabled:
            verdict = judge_mod.judge_renders(
                args.task, report.get("renders", []), judge_url, judge_model, judge_key,
                layout=report.get("layout"),
            )
            entry["judge"] = verdict
            if not verdict.get("error"):
                judge_ok = bool(verdict.get("matches")) and int(verdict.get("score") or 0) >= args.min_score
            with open(os.path.join(round_dir, "judge.json"), "w", encoding="utf-8") as handle:
                json.dump(verdict, handle, indent=2)
        round_ok = checks_ok and judge_ok
        entry["passed"] = round_ok

        if round_ok:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok)
            ok = True
            stop_reason = "all checks passed" + (" and the vision judge agrees" if verdict and not verdict.get("error") else "")
            history.append(entry)
            break

        if round_index == args.max_rounds:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok)
            history.append(entry)
            break

        if checks_ok and not judge_ok and fixer_name == "rules":
            stop_reason = "the vision judge says the shape does not match; the rules fixer cannot change the shape"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        current_sig = signature(report)
        if fixer_name == "rules" and current_sig == last_sig:
            stop_reason = "no progress since the last round"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break
        last_sig = current_sig

        if report.get("error"):
            last_line = report["error"].strip().splitlines()[-1] if report["error"].strip() else "error"
            attempt_log.append(f"Round {round_index}: the script raised {last_line}")
        elif checks_ok and not judge_ok:
            attempt_log.append(
                f"Round {round_index}: checks passed, but the vision judge said the model does NOT match the task "
                f"(score {verdict.get('score')}/10): {'; '.join(verdict.get('problems') or [])} "
                f"Fix: {verdict.get('fix') or 'none'}"
            )
        else:
            failed = [k for k, v in report.get("checks", {}).items() if not v]
            layout = report.get("layout") or {}
            layout_note = ""
            if layout:
                layout_note = (
                    f"; z_min={layout.get('z_min')} m, z_max={layout.get('z_max')} m, "
                    f"overlapping part pairs={len(layout.get('overlaps') or [])}"
                )
            attempt_log.append(
                f"Round {round_index}: failed checks {', '.join(failed) or 'none'}{layout_note}; "
                + "; ".join(report.get("warnings", []))
            )

        if verdict and not verdict.get("error") and checks_ok:
            report["judge"] = verdict
        if fixer_name == "llm":
            new_text, fix_desc = llm_fix(current_text, report, llm_cfg, task=args.task, history=attempt_log)
        else:
            new_text, fix_desc = rule_fix(current_text, report, args.target_size)

        if new_text is None:
            stop_reason = fix_desc
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        print_round(round_index, args.max_rounds, report, fix_desc=fix_desc, verdict=verdict, judge_ok=judge_ok)
        entry["fix"] = fix_desc
        history.append(entry)
        current_text = new_text
        with open(fixed_path, "w", encoding="utf-8") as handle:
            handle.write(current_text)

    final_path = os.path.join(out_dir, "final.py")
    shutil.copyfile(fixed_path, final_path)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as handle:
        json.dump({"fixer": fixer_name, "judge_model": judge_model or None,
                   "min_score": args.min_score, "task": args.task or None,
                   "start": start_script, "passed": ok,
                   "stop_reason": stop_reason, "rounds": history}, handle, indent=2)

    print(f"Fixer: {fixer_name}")
    if judge_enabled:
        print(f"Judge: {judge_model} (pass score >= {args.min_score})")
    print(f"Result: {'PASS' if ok else 'FAIL'} ({stop_reason})")
    print(f"Final script: {final_path}")
    print(f"History: {os.path.join(out_dir, 'history.json')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
