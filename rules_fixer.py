"""Deterministic rules fixer: edit the build script without any LLM call.

The fix block is appended after the original script and reruns from scratch every
round. Its state (which rules already worked, and accumulated floating moves) is
stored in the block header so later rounds do not drop earlier fixes.
"""

import json
import math
import re

RULE_BEGIN = "# >>> auto-fix"
RULE_END = "# <<< auto-fix"
RULE_STATE_PREFIX = "# auto-fix-state: "


def strip_rule_block(text):
    """Remove a previous auto-fix block so fixes do not pile up."""
    pattern = re.compile(r"\n*" + re.escape(RULE_BEGIN) + r".*?" + re.escape(RULE_END) + r"\n*", re.S)
    return pattern.sub("\n", text).rstrip() + "\n"


def _positive_float(value, default=None):
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number) or number <= 0.0:
        return default
    return number


def _finite_float(value, default=0.0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _sanitize_rule_state(state):
    """Keep only well-typed fields from a saved auto-fix state."""
    if not isinstance(state, dict):
        return {}
    sanitized = {
        "cleanup": state.get("cleanup") is True,
        "solidify": state.get("solidify") is True,
        "scale": state.get("scale") is True,
        "ground": state.get("ground") is True,
    }
    target_size = _positive_float(state.get("target_size"))
    if target_size is not None:
        sanitized["target_size"] = target_size
    if isinstance(state.get("moves"), list):
        sanitized["moves"] = state["moves"]
    return sanitized


def read_rule_state(script_text):
    """Read the fix state saved in the auto-fix block, or {} when there is none."""
    if not isinstance(script_text, str):
        return {}
    match = re.search(re.escape(RULE_BEGIN) + r".*?" + re.escape(RULE_END), script_text, re.S)
    if not match:
        return {}
    for line in match.group(0).splitlines():
        if line.startswith(RULE_STATE_PREFIX):
            try:
                state = json.loads(line[len(RULE_STATE_PREFIX):])
            except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
                return {}
            return _sanitize_rule_state(state)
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
        if not isinstance(source, (list, tuple)):
            continue
        for item in source:
            if isinstance(item, dict):
                names, delta = item.get("objects"), item.get("delta")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                names, delta = item
            else:
                continue
            if not names or not delta or not isinstance(delta, (list, tuple)):
                continue
            if isinstance(names, str):
                names = [names]
            try:
                key = tuple(str(name) for name in names)
                values = [float(delta[i]) if i < len(delta) else 0.0 for i in range(3)]
            except (TypeError, ValueError, KeyError, IndexError):
                continue
            if not key or not all(math.isfinite(value) for value in values):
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
    if not isinstance(report, dict):
        return []
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
    floating = layout.get("floating_parts") if isinstance(layout.get("floating_parts"), list) else []
    if not floating:
        return []
    raw_objects = report.get("objects") if isinstance(report.get("objects"), list) else []
    objects = [str(name) for name in raw_objects]
    shells = layout.get("shells") if isinstance(layout.get("shells"), list) else []
    total_shells = _finite_float(report.get("loose_parts"), 0.0)
    if total_shells and len(shells) < total_shells:
        return []  # shell list is truncated: cannot verify which object a shell belongs to
    moves = []
    for item in floating:
        if not isinstance(item, dict):
            continue
        raw_parts = item.get("parts")
        if isinstance(raw_parts, str):
            raw_parts = [raw_parts]
        if not isinstance(raw_parts, (list, tuple)):
            raw_parts = [item.get("name")] if item.get("name") else []
        parts = [str(part) for part in raw_parts]
        raw_vector = item.get("gap_vector") if isinstance(item.get("gap_vector"), (list, tuple)) else []
        delta = []
        for axis in range(3):
            value = -_finite_float(raw_vector[axis]) if axis < len(raw_vector) else 0.0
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
            if not isinstance(shell, dict):
                continue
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

    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    raw_dims = report.get("dimensions") if isinstance(report.get("dimensions"), (list, tuple)) else []
    dims = [_finite_float(value) for value in raw_dims[:3]]
    max_dim = max(dims) if dims else 0.0
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}

    degenerate_faces = _finite_float(report.get("degenerate_faces"), 0.0)
    need_cleanup = (not checks.get("no_loose_vertices")) or degenerate_faces > 0
    need_solidify = not checks.get("watertight")
    need_scale = max_dim <= 0.0 or abs(max_dim - target_size) / target_size > 0.25
    on_ground = checks.get("on_ground")
    if on_ground is None:
        on_ground = layout.get("on_ground", True)
    need_ground = not on_ground
    connected = checks.get("connected")
    if connected is None:
        connected = not layout.get("floating_parts")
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
        if scale and not need_scale:
            previous_target = _positive_float(previous.get("target_size"))
            if previous_target is not None:
                target_size = previous_target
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
