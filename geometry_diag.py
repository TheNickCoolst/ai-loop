"""World-space layout diagnosis of a built model. Pure Python, no bpy.

The harness measures the axis-aligned world-space bounding box of the whole
model and of every separate mesh shell (part). This module turns those numbers
into a small report: z_min / z_max, ground contact and part overlaps.

Z is up. The ground plane is Z = 0. A model stands on the ground when its
lowest point (z_min) is 0, up to a small tolerance.
"""

import math

DEFAULT_GROUND_TOL = 0.01
DEFAULT_GROUND_TOL_RATIO = 0.02
DEFAULT_MIN_OVERLAP_RATIO = 0.01

# Strong overlap warning: a part that is mostly buried inside a much bigger part.
DEFAULT_STRONG_OVERLAP_RATIO = 0.6
DEFAULT_STRONG_OVERLAP_SIZE_RATIO = 0.5

# Support-base / upright heuristic for multi-part models (tables, chairs, shelves).
SUPPORT_BAND_FRACTION = 0.15
SUPPORT_MIN_PARTS = 3
INVERTED_MIN_BASE_SHARE = 0.5
INVERTED_MIN_AREA_RATIO = 4.0


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _bbox_value(vector, axis):
    try:
        value = vector[axis]
    except (TypeError, IndexError, KeyError, AttributeError):
        return 0.0
    return _finite(value)


def _normalize_bounds(shell):
    """Return finite, ordered (min, max) bounds from a shell, or None when malformed."""
    if not isinstance(shell, dict):
        return None
    mn = shell.get("bbox_min")
    mx = shell.get("bbox_max")
    if not isinstance(mn, (list, tuple)) or not isinstance(mx, (list, tuple)):
        return None
    if len(mn) < 3 or len(mx) < 3:
        return None
    try:
        mins = [float(value) for value in mn[:3]]
        maxs = [float(value) for value in mx[:3]]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in mins + maxs):
        return None
    if any(mins[axis] > maxs[axis] for axis in range(3)):
        return None
    return mins, maxs


def _normalize_shells(shells):
    """Return shells with finite, ordered bbox bounds; malformed entries are skipped."""
    if shells is None:
        return []
    try:
        items = list(shells)
    except TypeError:
        return []
    normalized = []
    for index, shell in enumerate(items):
        bounds = _normalize_bounds(shell)
        if bounds is None:
            continue
        normalized.append({
            "name": str(shell.get("name", f"part{index}")),
            "bbox_min": bounds[0],
            "bbox_max": bounds[1],
        })
    return normalized


def _r(value, digits=4):
    return round(_finite(value), digits)


def _bbox_volume(bb_min, bb_max):
    volume = 1.0
    for axis in range(3):
        volume *= max(0.0, float(bb_max[axis]) - float(bb_min[axis]))
    return volume


def overlap_volume(a_min, a_max, b_min, b_max):
    """Volume of the intersection of two axis-aligned boxes (0 if they only touch)."""
    volume = 1.0
    for axis in range(3):
        span = min(float(a_max[axis]), float(b_max[axis])) - max(float(a_min[axis]), float(b_min[axis]))
        if span <= 0.0:
            return 0.0
        volume *= span
    return volume


def find_overlaps(shells, min_ratio=DEFAULT_MIN_OVERLAP_RATIO, limit=8):
    """Return significant overlaps between parts, largest first.

    shells: list of {"name": str, "bbox_min": [x, y, z], "bbox_max": [x, y, z]}
    ratio: overlap volume / bounding-box volume of the smaller part.
    Pairs that only touch (no common volume) are not reported.
    """
    shells = _normalize_shells(shells)
    overlaps = []
    for i in range(len(shells)):
        for j in range(i + 1, len(shells)):
            entry = _overlap_entry(shells[i], shells[j], min_ratio)
            if entry is not None:
                overlaps.append(entry)
    overlaps.sort(key=lambda item: item["volume"], reverse=True)
    return overlaps[:limit]


def _overlap_entry(a, b, min_ratio):
    """Build one overlap record for two normalized shells, or None if not significant."""
    volume = overlap_volume(a["bbox_min"], a["bbox_max"], b["bbox_min"], b["bbox_max"])
    if volume <= 0.0:
        return None
    vol_a = _bbox_volume(a["bbox_min"], a["bbox_max"])
    vol_b = _bbox_volume(b["bbox_min"], b["bbox_max"])
    smaller = min(vol_a, vol_b)
    larger = max(vol_a, vol_b)
    ratio = volume / smaller if smaller > 0.0 else 1.0
    if ratio < min_ratio:
        return None
    return {
        "a": a["name"],
        "b": b["name"],
        "volume": _r(volume),
        "ratio": _r(ratio, 3),
        "size_ratio": _r(smaller / larger, 3) if larger > 0.0 else 1.0,
    }


def _band_support(shells, z_low, z_high, xy_min, xy_max):
    """Count parts and summed footprint area (xy bounding boxes) in a z band."""
    parts = 0
    area = 0.0
    for shell in shells:
        mn = shell["bbox_min"]
        mx = shell["bbox_max"]
        if min(float(mx[2]), z_high) <= max(float(mn[2]), z_low):
            continue
        parts += 1
        span_x = min(float(mx[0]), xy_max[0]) - max(float(mn[0]), xy_min[0])
        span_y = min(float(mx[1]), xy_max[1]) - max(float(mn[1]), xy_min[1])
        if span_x > 0.0 and span_y > 0.0:
            area += span_x * span_y
    return parts, area


def diagnose_support(
    shells,
    bbox_min,
    bbox_max,
    *,
    band_fraction=SUPPORT_BAND_FRACTION,
    min_parts=SUPPORT_MIN_PARTS,
    min_base_share=INVERTED_MIN_BASE_SHARE,
    min_area_ratio=INVERTED_MIN_AREA_RATIO,
):
    """Support-base / upright heuristic for multi-part models.

    Compare the footprint area (summed part xy bounding boxes) of the lowest
    and the highest band of the model height. A table or chair has small legs
    at the bottom and a big flat top at the top. If the bottom band is a big
    slab that covers at least half the footprint and has at least 4x the area
    of the top band, the model looks upside down (inverted_support).
    Models with fewer than 3 parts (a mug with a handle) are not judged.
    """
    shells = _normalize_shells(shells)
    band_fraction = max(0.0, min(1.0, _finite(band_fraction, SUPPORT_BAND_FRACTION)))
    min_parts = int(_finite(min_parts, SUPPORT_MIN_PARTS))
    min_base_share = _finite(min_base_share, INVERTED_MIN_BASE_SHARE)
    min_area_ratio = _finite(min_area_ratio, INVERTED_MIN_AREA_RATIO)
    result = {
        "band_fraction": _r(band_fraction, 2),
        "parts": len(shells),
        "evaluated": False,
        "inverted_support": False,
        "bottom_parts": 0,
        "bottom_area": 0.0,
        "top_parts": 0,
        "top_area": 0.0,
        "footprint_area": 0.0,
    }
    if len(shells) < min_parts:
        return result
    metrics = _support_band_metrics(shells, bbox_min, bbox_max, band_fraction)
    if metrics is None:
        return result
    inverted = (
        metrics["bottom_area"] >= min_base_share * metrics["footprint"]
        and metrics["bottom_area"] >= min_area_ratio * metrics["top_area"]
    )
    result.update({
        "evaluated": True,
        "inverted_support": bool(inverted),
        "bottom_parts": metrics["bottom_parts"],
        "bottom_area": _r(metrics["bottom_area"]),
        "top_parts": metrics["top_parts"],
        "top_area": _r(metrics["top_area"]),
        "footprint_area": _r(metrics["footprint"]),
    })
    return result


def _support_band_metrics(shells, bbox_min, bbox_max, band_fraction):
    """Measure bottom and top band footprints; returns None for flat or empty footprints."""
    z_min = _bbox_value(bbox_min, 2)
    z_max = _bbox_value(bbox_max, 2)
    height = z_max - z_min
    if height <= 0.0:
        return None
    xy_min = [_bbox_value(bbox_min, 0), _bbox_value(bbox_min, 1)]
    xy_max = [_bbox_value(bbox_max, 0), _bbox_value(bbox_max, 1)]
    footprint = max(0.0, xy_max[0] - xy_min[0]) * max(0.0, xy_max[1] - xy_min[1])
    if footprint <= 0.0:
        return None
    band_fraction = max(0.0, min(1.0, _finite(band_fraction, SUPPORT_BAND_FRACTION)))
    band = height * band_fraction
    bottom_parts, bottom_area = _band_support(shells, z_min, z_min + band, xy_min, xy_max)
    top_parts, top_area = _band_support(shells, z_max - band, z_max, xy_min, xy_max)
    return {
        "bottom_parts": bottom_parts,
        "bottom_area": min(bottom_area, footprint),
        "top_parts": top_parts,
        "top_area": min(top_area, footprint),
        "footprint": footprint,
    }


def boxes_touch(a, b, tol):
    """True when two axis-aligned boxes touch or overlap within `tol` on every axis."""
    for axis in range(3):
        if float(a["bbox_min"][axis]) - tol > float(b["bbox_max"][axis]):
            return False
        if float(b["bbox_min"][axis]) - tol > float(a["bbox_max"][axis]):
            return False
    return True


def _gap_vector(a, b):
    """Signed gap from box a to box b per axis; a positive gap means b sits lower/left."""
    gaps = []
    for axis in range(3):
        a_min = float(a["bbox_min"][axis])
        a_max = float(a["bbox_max"][axis])
        b_min = float(b["bbox_min"][axis])
        b_max = float(b["bbox_max"][axis])
        if a_min > b_max:
            gaps.append(a_min - b_max)
        elif b_min > a_max:
            gaps.append(-(b_min - a_max))
        else:
            gaps.append(0.0)
    return gaps


def _move_phrase(name, direction, axis, gap, toward, vector):
    """Short instruction how to move a floating part until it touches `toward`."""
    if direction == "down":
        return f"move {name} down by {gap:.3f} m to touch {toward}"
    if direction == "up":
        return f"move {name} up by {gap:.3f} m to touch {toward}"
    if direction and direction[0] in "+-":
        return f"move {name} in {direction.upper()} by {gap:.3f} m to touch {toward}"
    steps = []
    for idx, label in ((0, "X"), (1, "Y"), (2, "Z")):
        value = float(vector[idx])
        if value > 0.0:
            steps.append(f"{value:.3f} m in -{label}")
        elif value < 0.0:
            steps.append(f"{abs(value):.3f} m in +{label}")
    return f"move {name} closer to {toward} by " + ", ".join(steps)


def _connected_groups(shells, tol):
    """Group normalized shell indices that touch within tol (union-find)."""
    count = len(shells)
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(count):
        for j in range(i + 1, count):
            if boxes_touch(shells[i], shells[j], tol):
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    parent[root_j] = root_i
    groups = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _component_bounds(shells, indices):
    return {
        "bbox_min": [min(float(shells[i]["bbox_min"][axis]) for i in indices) for axis in range(3)],
        "bbox_max": [max(float(shells[i]["bbox_max"][axis]) for i in indices) for axis in range(3)],
    }


def _closest_grounded(shells, comp, grounded_indices):
    best = None
    for other_index in grounded_indices:
        other = shells[other_index]
        vector = _gap_vector(comp, other)
        distance = math.sqrt(sum(value * value for value in vector))
        if best is None or distance < best[0] - 1e-9:
            best = (distance, vector, str(other.get("name", f"part{other_index}")))
    return best


def _axis_description(vector, distance):
    nonzero = [axis for axis in range(3) if abs(vector[axis]) > 1e-9]
    axis = None
    direction = None
    gap = distance
    if len(nonzero) == 1:
        idx = nonzero[0]
        axis = "xyz"[idx]
        gap = abs(vector[idx])
        sign = "+" if vector[idx] > 0.0 else "-"
        if idx == 2:
            direction = "down" if vector[idx] > 0.0 else "up"
        else:
            direction = ("-" if sign == "+" else "+") + axis
    return axis, direction, gap


def _floating_part(shells, indices, grounded_indices):
    part_names = [str(shells[i].get("name", f"part{i}")) for i in indices]
    name = ", ".join(part_names)
    comp = _component_bounds(shells, indices)
    distance, vector, toward = _closest_grounded(shells, comp, grounded_indices)
    axis, direction, gap = _axis_description(vector, distance)
    return {
        "parts": part_names,
        "name": name,
        "toward": toward,
        "gap": _r(gap),
        "gap_vector": [_r(value) for value in vector],
        "axis": axis,
        "direction": direction,
        "move": _move_phrase(name, direction, axis, gap, toward, vector),
    }


def diagnose_connectivity(shells, bbox_min, bbox_max, *, tolerance):
    """Connected-components check between parts via bounding-box contact.

    Two parts are connected when their bounding boxes touch or overlap within
    `tolerance` on every axis. A component is grounded when one of its parts
    reaches the ground plane (z_min <= tolerance). Every other component is a
    floating_part with the gap and the move that makes it touch a grounded part.
    When no part is grounded at all, the global `floating` flag already reports
    it and this check stays quiet.
    """
    shells = _normalize_shells(shells)
    tol = max(0.0, _finite(tolerance, DEFAULT_GROUND_TOL))
    result = {
        "evaluated": False,
        "tolerance": _r(tol),
        "components": 0,
        "grounded_components": 0,
        "floating_parts": [],
    }
    if not shells:
        return result
    groups = _connected_groups(shells, tol)
    grounded_groups = [indices for indices in groups
                       if any(float(shells[i]["bbox_min"][2]) <= tol for i in indices)]
    floating_groups = [indices for indices in groups if indices not in grounded_groups]
    result["evaluated"] = True
    result["components"] = len(groups)
    result["grounded_components"] = len(grounded_groups)
    if not grounded_groups:
        return result

    grounded_indices = [i for indices in grounded_groups for i in indices]
    floating_parts = [_floating_part(shells, indices, grounded_indices)
                      for indices in floating_groups]
    floating_parts.sort(key=lambda item: item["gap"], reverse=True)
    result["floating_parts"] = floating_parts
    return result


def _empty_layout(ground_tol):
    return {
        "z_min": 0.0,
        "z_max": 0.0,
        "height": 0.0,
        "ground_tolerance": _r(ground_tol),
        "on_ground": False,
        "below_ground": False,
        "floating": False,
        "ground_gap": 0.0,
        "overlaps": [],
        "support": diagnose_support([], [0, 0, 0], [0, 0, 0]),
        "connectivity": {
            "evaluated": False,
            "tolerance": _r(ground_tol),
            "components": 0,
            "grounded_components": 0,
            "floating_parts": [],
        },
        "floating_parts": [],
        "shells": [],
    }


def diagnose(
    bbox_min,
    bbox_max,
    shells=(),
    *,
    ground_tol=DEFAULT_GROUND_TOL,
    ground_tol_ratio=DEFAULT_GROUND_TOL_RATIO,
    max_shells=16,
):
    """Build the layout report from the world-space bounding box and the parts."""
    ground_tol = max(0.0, _finite(ground_tol, DEFAULT_GROUND_TOL))
    ground_tol_ratio = max(0.0, _finite(ground_tol_ratio, DEFAULT_GROUND_TOL_RATIO))
    shells = _normalize_shells(shells)
    if not shells:
        return _empty_layout(ground_tol)
    safe_min, safe_max = _safe_bbox(bbox_min, bbox_max)
    z_min = safe_min[2]
    z_max = safe_max[2]
    height = max(0.0, z_max - z_min)
    tolerance = max(ground_tol, height * ground_tol_ratio)
    below_ground = z_min < -tolerance
    floating = z_min > tolerance
    connectivity = diagnose_connectivity(shells, safe_min, safe_max, tolerance=tolerance)
    return {
        "z_min": _r(z_min),
        "z_max": _r(z_max),
        "height": _r(height),
        "ground_tolerance": _r(tolerance),
        "on_ground": not below_ground and not floating,
        "below_ground": below_ground,
        "floating": floating,
        "ground_gap": _r(z_min),
        "overlaps": find_overlaps(shells),
        "support": diagnose_support(shells, safe_min, safe_max),
        "connectivity": connectivity,
        "floating_parts": connectivity["floating_parts"],
        "shells": _listed_shells(shells, max_shells),
    }


def _safe_bbox(bbox_min, bbox_max):
    safe_min = [_bbox_value(bbox_min, axis) for axis in range(3)]
    safe_max = [_bbox_value(bbox_max, axis) for axis in range(3)]
    for axis in range(3):
        if safe_min[axis] > safe_max[axis]:
            safe_min[axis], safe_max[axis] = safe_max[axis], safe_min[axis]
    return safe_min, safe_max


def _listed_shells(shells, max_shells):
    try:
        limit = max(0, int(max_shells))
    except (TypeError, ValueError, OverflowError):
        limit = 16
    listed = []
    for index, shell in enumerate(shells[:limit]):
        mn = [float(v) for v in shell["bbox_min"]]
        mx = [float(v) for v in shell["bbox_max"]]
        listed.append({
            "name": str(shell.get("name", f"part{index}")),
            "bbox_min": [_r(v) for v in mn],
            "bbox_max": [_r(v) for v in mx],
        })
    return listed


def _ground_warning(layout, z_min):
    if layout.get("below_ground"):
        return (
            f"model goes {abs(z_min):.3f} m below the ground plane (z_min = {z_min:.3f} m): "
            "move every part up"
        )
    if layout.get("floating"):
        return (
            f"model floats {z_min:.3f} m above the ground plane (z_min = {z_min:.3f} m): "
            "move every part down"
        )
    return None


def _support_warning(layout):
    support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
    if not support.get("inverted_support"):
        return None
    fraction = max(0.0, min(1.0, _finite(support.get("band_fraction"), SUPPORT_BAND_FRACTION)))
    percent = int(round(100 * fraction))
    return (
        "inverted_support: the model looks upside down: the lowest "
        f"{percent}% of its height "
        f"has {_finite(support.get('bottom_area'))} m^2 footprint area ({_finite(support.get('bottom_parts'))} parts), "
        f"the highest part only {_finite(support.get('top_area'))} m^2 ({_finite(support.get('top_parts'))} parts). "
        "The big flat part (tabletop, seat) must be at the top, the small legs/feet at the bottom"
    )


def _as_items(value):
    if isinstance(value, (list, tuple)):
        return value
    return []


def _floating_warnings(layout):
    warnings = []
    for item in _as_items(layout.get("floating_parts")):
        if not isinstance(item, dict):
            continue
        gap = _finite(item.get("gap"), 0.0)
        warnings.append(
            f"floating_part: {item.get('name')} touches neither the ground nor a grounded part "
            f"(gap {gap} m to {item.get('toward')}): {item.get('move')}"
        )
    return warnings


def _overlap_warnings(layout, strong_overlap_ratio, max_size_ratio):
    warnings = []
    strong_overlap_ratio = _finite(strong_overlap_ratio, DEFAULT_STRONG_OVERLAP_RATIO)
    max_size_ratio = _finite(max_size_ratio, DEFAULT_STRONG_OVERLAP_SIZE_RATIO)
    for item in _as_items(layout.get("overlaps")):
        if not isinstance(item, dict):
            continue
        ratio = _finite(item.get("ratio", 0.0), 0.0)
        size_ratio = _finite(item.get("size_ratio", 1.0), 1.0)
        if ratio >= strong_overlap_ratio and size_ratio <= max_size_ratio:
            percent = int(round(100.0 * ratio))
            warnings.append(
                f"parts {item.get('a')} and {item.get('b')} overlap deeply "
                f"({_finite(item.get('volume'))} m^3, {percent}% of the smaller part)"
            )
    return warnings


def layout_warnings(
    layout,
    strong_overlap_ratio=DEFAULT_STRONG_OVERLAP_RATIO,
    max_size_ratio=DEFAULT_STRONG_OVERLAP_SIZE_RATIO,
):
    """Short human-readable warnings for a layout report."""
    warnings = []
    if not isinstance(layout, dict) or not layout.get("shells"):
        return warnings
    z_min = _finite(layout.get("z_min"), 0.0)
    ground = _ground_warning(layout, z_min)
    if ground:
        warnings.append(ground)
    support = _support_warning(layout)
    if support:
        warnings.append(support)
    warnings.extend(_floating_warnings(layout))
    warnings.extend(_overlap_warnings(layout, strong_overlap_ratio, max_size_ratio))
    return warnings


PREFLIGHT_CHECKS = ("build", "on_ground", "upright", "connected", "overlaps")


def _preflight_deep_overlaps(overlaps):
    deep = []
    for item in _as_items(overlaps):
        if not isinstance(item, dict):
            continue
        ratio = _finite(item.get("ratio", 0.0), 0.0)
        size_ratio = _finite(item.get("size_ratio", 1.0), 1.0)
        if ratio >= DEFAULT_STRONG_OVERLAP_RATIO and size_ratio <= DEFAULT_STRONG_OVERLAP_SIZE_RATIO:
            deep.append({
                "a": item.get("a"),
                "b": item.get("b"),
                "ratio": ratio,
            })
    return deep


def _preflight_checks(built, on_ground, upright, connected, deep_overlaps):
    checks = {
        "build": built,
        "on_ground": built and on_ground,
        "upright": built and upright,
        "connected": built and connected,
        "overlaps": built and not deep_overlaps,
    }
    if not built:
        failed = ["build"]
    else:
        failed = [name for name in PREFLIGHT_CHECKS if not checks[name]]
    return checks, failed


def _preflight_layout_facts(layout, on_ground, upright, connected, overlaps, deep_overlaps):
    floating = _as_items(layout.get("floating_parts"))
    return {
        "z_min": _json_safe(layout.get("z_min")),
        "z_max": _json_safe(layout.get("z_max")),
        "on_ground": on_ground,
        "upright": upright,
        "connected": connected,
        "floating_parts": [
            {
                "name": _json_safe(item.get("name")),
                "gap": _json_safe(item.get("gap")),
                "move": _json_safe(item.get("move")),
            }
            for item in floating[:8]
            if isinstance(item, dict)
        ],
        "overlap_pairs": len(overlaps),
        "deep_overlaps": deep_overlaps,
    }


def _preflight_error(error):
    if not error:
        return error
    text = str(error).strip()
    return text.splitlines()[-1] if text else "build error"


def preflight_report(report):
    """Compact pre-flight verdict from a harness report, without any LLM or vision call.

    Checks: build, on_ground, upright (inverted_support), connected
    (floating_part) and overlaps (no deep overlap warning). Returns a small
    JSON-friendly dict with the failed check names and the key layout facts.
    """
    report = report if isinstance(report, dict) else {}
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
    checks_in = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
    floating = _as_items(layout.get("floating_parts"))
    overlaps = _as_items(layout.get("overlaps"))

    built = not report.get("error") and bool(report.get("objects") or checks_in.get("has_mesh"))
    on_ground = bool(checks_in.get("on_ground", layout.get("on_ground", False)))
    upright = bool(checks_in.get("upright", not support.get("inverted_support", False)))
    connected = bool(checks_in.get("connected", not floating))
    deep_overlaps = _preflight_deep_overlaps(overlaps)
    checks, failed = _preflight_checks(built, on_ground, upright, connected, deep_overlaps)
    return {
        "stage": "preflight",
        "ok": built and not failed,
        "checks": checks,
        "failed": failed,
        "layout": _preflight_layout_facts(layout, on_ground, upright, connected, overlaps, deep_overlaps),
        "warnings": layout_warnings(layout) if layout else [],
        "error": _preflight_error(report.get("error")),
        "dimensions": _json_safe(report.get("dimensions", [])) if isinstance(report.get("dimensions"), (list, tuple)) else [],
    }
